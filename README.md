# KVSentinel

KVSentinel packs one 16-token × 64-value FP16 block into INT8, adds a CRC-32
for accidental corruption, and verifies integrity before returning decoded data.

| Milestone | Status in this snapshot |
|---|---|
| Portable Python reference and deterministic tests | Implemented and run |
| CUDA pack and verified unpack for PyTorch | Source included, hardware validation pending |
| GPUForge worker timing and JSON benchmark report | Adapted; CPU report checked, CUDA event path pending |
| FP16 model baseline | Runner included, GPU measurements pending |
| Compressed model cache, RTL checker, RTL Debug Agent | Later milestones |

## Open it in VS Code

Extract the archive and open the **KVSentinel** folder with **File → Open Folder**.
Run commands in the integrated terminal at the project root. Codex in VS Code can
work from this folder. Read `HANDOFF.md` for verified results and the next tasks.

## Run on a Mac or any machine with Python 3.11+

The CPU path uses only the standard library.

```sh
python3 -m unittest discover -s tests -v
python3 -m kvsentinel.benchmark --backend cpu --blocks 16 --output results/cpu-smoke.json
python3 -m kvsentinel.benchmark --backend cpu --blocks 10000 --trials 0 --output results/cpu-verify-10000.json
```

## Run the real CUDA checks

Use a compatible NVIDIA host with a working GPU driver, CUDA-enabled PyTorch, a
matching CUDA development toolkit (`nvcc`), a supported host C++ compiler, NumPy,
and Ninja. For an RTX 5060, use a toolkit and PyTorch build that support its
Blackwell architecture. The Python adapter compiles the extension on first use.

```sh
nvidia-smi
nvcc --version
python3 -m kvsentinel.benchmark --backend cuda --blocks 16 --trials 0 --output results/cuda-smoke.json
python3 -m kvsentinel.benchmark --backend cuda --blocks 10000 --trials 0 --output results/cuda-verify-10000.json
python3 -m kvsentinel.benchmark --backend cuda --blocks 1024 --warmup 10 --trials 30 --output results/cuda-codec.json
```

The CUDA runner checks encoded and decoded bytes against the Python reference
before timing. It also exercises a corrupted header and an unexpected block ID.
A CUDA run requires an actual device and returns an error if the prerequisites
are missing. CUDA timing measures launches over preallocated buffers and excludes
host transfers, framework allocation, and model inference. Effective bandwidth is
logical input and output bytes divided by time. The JSON preserves raw samples,
seed, input digest, environment metadata, and the CUDA extension digest.

The timing helper in `kvsentinel/csrc/cuda_timing.cuh` adapts the warm-up and CUDA
event loop from `GPUForge/cuda/transpose_worker.cu` in
`GPUForge_Phase1_Starter.zip` (SHA-256
`37e78f39ff98d47ad36fd7f882320518eaec328b1f75b5b8045a615f0b415fad`).
The KV codec is the workload for this benchmark.

## Take the stock FP16 baseline

With CUDA-enabled PyTorch and a Qwen2-compatible Transformers release that exposes
`logits_to_keep`, run the stock-cache benchmark. The first run may download model
files from Hugging Face. Use an exact model revision and record installed
dependency versions when preparing published results.

```sh
python3 -m kvsentinel.fp16_baseline --contexts 512 2048 8192 --output results/qwen-fp16.json
```

This baseline records per-trial prefill-to-first-token time, decode speed, and
peak allocated and reserved memory on synthetic token IDs. The compressed
model-cache path and model quality comparison are separate milestones.

## Wire format v1

| Offset | Length | Contents |
|---:|---:|---|
| 0 | 1 byte | Signed binary exponent, from −30 through 10 |
| 1 | 1 byte | Reserved flags, zero in a valid block |
| 2 | 2 bytes | Unsigned little-endian block ID, scoped by the caller |
| 4 | 1,024 bytes | Signed INT8 values in token-major order, each between −127 and 127 |
| 1,028 | 4 bytes | Little-endian standard reflected CRC-32 over bytes 0–1,027 |

The encoder takes finite FP16 and uses the smallest allowed exponent for which
`127 × 2^e` covers the largest input magnitude. An all-zero block uses −30. It
rounds to nearest with ties to even. Decoding saturates to finite FP16 before
conversion, which handles values near the ends of the FP16 range. A block with a
malformed header or an incorrect expected ID is rejected even when its CRC passes.

The GPU returns a per-block validity tensor. An invalid decode row is filled
with zeros for deterministic behavior. The caller must check validity before
using any decoded row. Keep a sequence's trailing 0–15 tokens in FP16 in the
future model cache adapter. This codec consumes full blocks.

A full block occupies 1,032 bytes versus 2,048 bytes for its FP16 data, a 49.6%
reduction in stored block bytes. End-to-end GPU peak memory, model quality, and
inference speed require measurements on the model path.
