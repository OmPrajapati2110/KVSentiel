# KVSentinel development handoff

The wire format and independent Python reference are in `kvsentinel/codec.py`.
The PyTorch extension is in `kvsentinel/csrc/` and loads through
`kvsentinel/gpu.py`. The benchmark lives in `kvsentinel/benchmark.py`.

| Order | Next work | Evidence to save |
|---|---|---|
| 1 | Run the CUDA smoke and 10,000-block checks on the RTX 5060. Fix any build or runtime problems against the captured environment. | Exact wire bytes against the Python reference, rejection of corrupted data, and the GPU/driver shown in the report |
| 2 | Benchmark the build. Profile packing and verified unpacking separately. Use the serial CRC as the initial kernel baseline. | Raw CUDA event timings and a profiler capture with the tested shapes |
| 3 | Run the included `kvsentinel.fp16_baseline` command with Qwen2.5-0.5B. Add one model-cache adapter with full blocks encoded and tail tokens kept in FP16. Reject a damaged cache before passing it to attention. | Peak allocated and reserved GPU memory, decode latency, and model quality against FP16 and an existing quantized cache |
| 4 | Build a streaming RTL checker, using the same wire bytes in its scoreboard. | Clean and damaged vectors, reset and backpressure traces, and independent assertions |
| 5 | Connect RTL Debug Agent to held-out checker defects after the regression works. | Verified fixes against a baseline and logs for each case |

The initial implementation uses consecutive unsigned 16-bit block IDs in the
benchmark, a serial CRC inside the kernels, and an independent CPU reference.
For model integration, choose an ID namespace per cache stream or shard and keep
track of the full block identity in the surrounding cache metadata. Prefix replay
or a clean copy can supply recovery after a check fails. Recovery latency is a
separate measurement.
