#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "cuda_timing.cuh"

namespace {
constexpr int kValues = 1024;
constexpr int kHeaderBytes = 4;
constexpr int kBodyBytes = kHeaderBytes + kValues;
constexpr int kBlockBytes = kBodyBytes + 4;
constexpr int kMinExponent = -30;
constexpr int kMaxExponent = 10;
constexpr int kThreads = 256;
constexpr float kHalfLimit = 65504.0f;

// Standard reflected CRC-32/ISO-HDLC used by Python zlib. This serial
// implementation is the correctness baseline for later optimization.
__device__ uint32_t checksum(const uint8_t* data) {
    uint32_t crc = 0xffffffffu;
    for (int i = 0; i < kBodyBytes; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
    }
    return ~crc;
}

__device__ int signed_byte(uint8_t value) {
    return value < 128 ? value : static_cast<int>(value) - 256;
}

__global__ void encode_blocks(
    const __half* input, const int32_t* ids, uint8_t* output, bool* accepted) {
    const auto row = static_cast<int64_t>(blockIdx.x);
    const int lane = threadIdx.x;
    const __half* source = input + row * kValues;
    uint8_t* block = output + row * kBlockBytes;
    __shared__ float maxima[kThreads];
    __shared__ int exponent;
    __shared__ bool valid;

    float magnitude = 0.0f;
    for (int i = lane; i < kValues; i += kThreads) {
        const float value = fabsf(__half2float(source[i]));
        magnitude = isfinite(value) ? fmaxf(magnitude, value) : CUDART_INF_F;
    }
    maxima[lane] = magnitude;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        const int id = ids[row];
        valid = isfinite(maxima[0]) && id >= 0 && id <= 65535;
        exponent = kMinExponent;
        if (valid) {
            while (maxima[0] > ldexpf(127.0f, exponent)) {
                ++exponent;
            }
        }
        block[0] = static_cast<uint8_t>(exponent);
        block[1] = valid ? 0 : 128;
        block[2] = valid ? static_cast<uint8_t>(id) : 0;
        block[3] = valid ? static_cast<uint8_t>(id >> 8) : 0;
        accepted[row] = valid;
    }
    __syncthreads();
    for (int i = lane; i < kValues; i += kThreads) {
        const int quantized = valid ? __float2int_rn(ldexpf(__half2float(source[i]), -exponent)) : 0;
        block[kHeaderBytes + i] = static_cast<uint8_t>(quantized);
    }
    __syncthreads();
    if (lane == 0) {
        const uint32_t crc = checksum(block);
        for (int i = 0; i < 4; ++i) {
            block[kBodyBytes + i] = static_cast<uint8_t>(crc >> (8 * i));
        }
    }
}

__global__ void decode_blocks(
    const uint8_t* input, const int32_t* ids, __half* output, bool* accepted) {
    const auto row = static_cast<int64_t>(blockIdx.x);
    const int lane = threadIdx.x;
    const uint8_t* block = input + row * kBlockBytes;
    __half* restored = output + row * kValues;
    __shared__ int exponent;
    __shared__ bool valid;

    if (lane == 0) {
        uint32_t stored_crc = 0;
        for (int i = 0; i < 4; ++i) {
            stored_crc |= static_cast<uint32_t>(block[kBodyBytes + i]) << (8 * i);
        }
        exponent = signed_byte(block[0]);
        const int id = block[2] | (static_cast<int>(block[3]) << 8);
        valid = stored_crc == checksum(block) && block[1] == 0 &&
            exponent >= kMinExponent && exponent <= kMaxExponent && ids[row] == id;
        if (valid) {
            for (int i = kHeaderBytes; i < kBodyBytes; ++i) {
                if (block[i] == 128) {
                    valid = false;
                    break;
                }
            }
        }
        accepted[row] = valid;
    }
    __syncthreads();
    for (int i = lane; i < kValues; i += kThreads) {
        float scaled = 0.0f;
        if (valid) {
            scaled = ldexpf(static_cast<float>(signed_byte(block[kHeaderBytes + i])), exponent);
            scaled = fminf(kHalfLimit, fmaxf(-kHalfLimit, scaled));
        }
        restored[i] = __float2half_rn(scaled);
    }
}

void validate(const at::Tensor& input, const at::Tensor& ids, bool decode) {
    TORCH_CHECK(input.is_cuda() && ids.device() == input.device(),
                "data and IDs must be on the same CUDA device");
    TORCH_CHECK(input.is_contiguous() && ids.is_contiguous(), "expected contiguous tensors");
    TORCH_CHECK(input.scalar_type() == (decode ? at::kByte : at::kHalf), "unexpected dtype");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == (decode ? kBlockBytes : kValues),
                "expected [blocks, 1032] encoded or [blocks, 1024] FP16");
    TORCH_CHECK(input.size(0) <= std::numeric_limits<int>::max(), "too many blocks");
    TORCH_CHECK(ids.scalar_type() == at::kInt && ids.dim() == 1 && ids.size(0) == input.size(0),
                "expected one int32 ID per block");
}

struct Buffers {
    at::Tensor output;
    at::Tensor valid;
};

Buffers allocate(const at::Tensor& input, bool decode) {
    return {
        at::empty({input.size(0), decode ? kValues : kBlockBytes},
                  input.options().dtype(decode ? at::kHalf : at::kByte)),
        at::empty({input.size(0)}, input.options().dtype(at::kBool)),
    };
}

void launch(const at::Tensor& input, const at::Tensor& ids, const Buffers& buffers,
            bool decode, cudaStream_t stream) {
    const auto blocks = static_cast<unsigned int>(input.size(0));
    if (blocks == 0) {
        return;
    }
    if (decode) {
        decode_blocks<<<blocks, kThreads, 0, stream>>>(
            input.data_ptr<uint8_t>(), ids.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(buffers.output.data_ptr<at::Half>()),
            buffers.valid.data_ptr<bool>());
    } else {
        encode_blocks<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(input.data_ptr<at::Half>()),
            ids.data_ptr<int32_t>(), buffers.output.data_ptr<uint8_t>(),
            buffers.valid.data_ptr<bool>());
    }
    gpuforge::check(cudaGetLastError());
}

std::vector<at::Tensor> transform(at::Tensor input, at::Tensor ids, bool decode) {
    validate(input, ids, decode);
    const c10::cuda::CUDAGuard guard(input.device());
    const Buffers buffers = allocate(input, decode);
    launch(input, ids, buffers, decode, c10::cuda::getCurrentCUDAStream(input.get_device()));
    return {buffers.output, buffers.valid};
}
}  // namespace

std::vector<at::Tensor> pack_cuda(at::Tensor input, at::Tensor ids) {
    return transform(input, ids, false);
}

std::vector<at::Tensor> unpack_cuda(at::Tensor input, at::Tensor ids) {
    return transform(input, ids, true);
}

std::vector<float> time_cuda(
    at::Tensor input, at::Tensor ids, bool decode, int warmup, int trials) {
    validate(input, ids, decode);
    TORCH_CHECK(input.size(0) > 0 && warmup >= 0 && trials >= 10, "invalid benchmark workload");
    const c10::cuda::CUDAGuard guard(input.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    const Buffers buffers = allocate(input, decode);
    return gpuforge::measure([&] { launch(input, ids, buffers, decode, stream); }, stream, warmup, trials);
}

std::vector<int> cuda_versions() {
    int driver;
    int runtime;
    gpuforge::check(cudaDriverGetVersion(&driver));
    gpuforge::check(cudaRuntimeGetVersion(&runtime));
    return {driver, runtime};
}
