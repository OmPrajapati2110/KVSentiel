#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <vector>

// Adapted from GPUForge/cuda/transpose_worker.cu in GPUForge_Phase1_Starter.zip.
// Each CUDA event pair measures one launch on the supplied stream.
namespace gpuforge {
inline void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

class Event {
public:
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t value{};
};

template <typename Launch>
std::vector<float> measure(Launch launch, cudaStream_t stream, int warmup, int trials) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    check(cudaStreamSynchronize(stream));
    Event start;
    Event stop;
    std::vector<float> samples;
    samples.reserve(trials);
    for (int i = 0; i < trials; ++i) {
        check(cudaEventRecord(start.value, stream));
        launch();
        check(cudaEventRecord(stop.value, stream));
        check(cudaEventSynchronize(stop.value));
        float ms;
        check(cudaEventElapsedTime(&ms, start.value, stop.value));
        if (!std::isfinite(ms) || ms <= 0) {
            throw std::runtime_error("Invalid CUDA event timing");
        }
        samples.push_back(ms * 1000.0f);
    }
    return samples;
}
}  // namespace gpuforge
