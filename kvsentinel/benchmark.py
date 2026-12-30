"""Verify both codec paths and record raw benchmark samples as JSON."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns

from . import codec


def workload(blocks, seed):
    rng = random.Random(seed)
    payload = bytearray()
    for row in range(blocks):
        if row == 0:
            values = [0.0] * codec.VALUES
        elif row == 1:
            values = [-65504.0, 65504.0, 2 ** -24, -(2 ** -24)] * (codec.VALUES // 4)
        else:
            scale = math.ldexp(1.0, rng.randint(-23, 15))
            values = [rng.uniform(-1.0, 1.0) * scale for _ in range(codec.VALUES)]
        payload.extend(codec.FP16.pack(*values))
    return payload


def rows(data, size):
    return (data[offset:offset + size] for offset in range(0, len(data), size))


def pack_batch(payload):
    return [codec.pack_block(block, block_id) for block_id, block in
            enumerate(rows(payload, codec.FP16.size))]


def unpack_batch(encoded):
    return [codec.unpack_block(block, expected_id=block_id).fp16 for block_id, block in
            enumerate(encoded)]


def run_reference(payload, warmup, trials):
    encoded = pack_batch(payload)
    restored = unpack_batch(encoded)
    worst_error = 0.0
    for block_id, (block, decoded) in enumerate(zip(rows(payload, codec.FP16.size), restored)):
        error = max(abs(a - b) for a, b in zip(codec.FP16.unpack(block), codec.FP16.unpack(decoded)))
        exponent = codec.HEADER.unpack_from(encoded[block_id])[0]
        if error > math.ldexp(1.0, exponent - 1):
            raise RuntimeError(f"quantization error outside the bound at block {block_id}")
        worst_error = max(worst_error, error)

    def timings(call):
        for _ in range(warmup if trials else 0):
            call()
        samples = []
        for _ in range(trials):
            start = perf_counter_ns()
            call()
            samples.append((perf_counter_ns() - start) / 1000)
        return samples

    return encoded, restored, worst_error, {
        "pack": timings(lambda: pack_batch(payload)),
        "unpack": timings(lambda: unpack_batch(encoded)),
    }


def run_cuda(payload, encoded, restored, warmup, trials):
    from .gpu import extension
    lib = extension()
    import torch

    blocks = len(encoded)
    ids = torch.arange(blocks, dtype=torch.int32, device="cuda")
    inputs = torch.frombuffer(payload, dtype=torch.float16).reshape(blocks, codec.VALUES).cuda()
    gpu_encoded, pack_ok = lib.pack(inputs, ids)
    gpu_decoded, unpack_ok = lib.unpack(gpu_encoded, ids)
    if not pack_ok.all().item() or not unpack_ok.all().item():
        raise RuntimeError("CUDA rejected a valid block")
    if gpu_encoded.cpu().numpy().tobytes() != b"".join(encoded):
        raise RuntimeError("CUDA encoded bytes differ from the Python reference")
    if gpu_decoded.cpu().numpy().tobytes() != b"".join(restored):
        raise RuntimeError("CUDA reconstructed FP16 bytes differ from the Python reference")

    damaged = gpu_encoded[:1].clone()
    damaged[0, 0] ^= 1
    blocked, valid = lib.unpack(damaged, ids[:1])
    if valid.any().item() or blocked.count_nonzero().item():
        raise RuntimeError("CUDA released a block with a damaged header")
    _, valid = lib.unpack(gpu_encoded[:1], ids[:1] + 1)
    if valid.any().item():
        raise RuntimeError("CUDA accepted the wrong block ID")

    return {
        "pack": lib.measure(inputs, ids, False, warmup, trials) if trials else [],
        "unpack": lib.measure(gpu_encoded, ids, True, warmup, trials) if trials else [],
    }, {
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "pytorch": torch.__version__,
        "cuda_driver": lib.versions()[0],
        "cuda_runtime": lib.versions()[1],
        "worker_sha256": hashlib.sha256(Path(lib.__file__).read_bytes()).hexdigest(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2110)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--trials", type=int, default=10, help="0 verifies without measuring")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 2 <= args.blocks <= 65536:
        parser.error("--blocks must be 2..65536")
    if args.warmup < 0 or (args.trials != 0 and args.trials < 10):
        parser.error("--warmup must be nonnegative and --trials must be 0 or at least 10")

    payload = workload(args.blocks, args.seed)
    cpu_trials = args.trials if args.backend == "cpu" else 0
    encoded, restored, worst_error, samples = run_reference(payload, args.warmup, cpu_trials)
    machine = {"platform": platform.platform(), "python": platform.python_version()}
    if args.backend == "cuda":
        try:
            samples, gpu_machine = run_cuda(payload, encoded, restored, args.warmup, args.trials)
        except RuntimeError as error:
            print(f"CUDA run failed: {error}", file=sys.stderr)
            return 1
        machine.update(gpu_machine)
    report = {
        "backend": args.backend,
        "simulated": False,
        "timing_scope": ("CUDA kernels, preallocated buffers" if args.backend == "cuda"
                         else "CPU reference, including Python allocations and checks"),
        "blocks": args.blocks,
        "seed": args.seed,
        "warmup": args.warmup if args.trials else 0,
        "trials": args.trials,
        "environment": machine,
        "input_sha256": hashlib.sha256(payload).hexdigest(),
        "fp16_bytes_per_block": codec.FP16.size,
        "encoded_bytes_per_block": codec.BLOCK_BYTES,
        "validation": {
            "reference_error_bound": "passed",
            "gpu_bit_exact_and_corruption_check": "passed" if args.backend == "cuda" else "not executed",
            "worst_abs_error": worst_error,
        },
        "measurements": {},
    }
    for operation, durations in samples.items():
        if durations:
            latency = statistics.median(durations)
            report["measurements"][operation] = {
                "latency_us_p50": latency,
                "latency_us_p95": sorted(durations)[math.ceil(len(durations) * 0.95) - 1],
                "samples_us": durations,
                "effective_payload_gb_s": args.blocks * (codec.FP16.size + codec.BLOCK_BYTES) / (latency * 1000),
            }
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
