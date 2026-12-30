"""Measure the stock Qwen2 FP16 cache before replacing it with the KVSentinel codec."""

import argparse
import json
from pathlib import Path
from time import perf_counter


def measure(torch, model, prompt, new_tokens):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = perf_counter()
    result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    token = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    first_token_ms = (perf_counter() - start) * 1000

    start = perf_counter()
    for _ in range(new_tokens - 1):
        result = model(input_ids=token, past_key_values=result.past_key_values,
                       use_cache=True, logits_to_keep=1)
        token = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    decode_ms = (perf_counter() - start) * 1000
    return {
        "first_token_ms": first_token_ms,
        "decode_ms_per_token_per_sequence": decode_ms / (new_tokens - 1),
        "decode_tokens_per_second": (new_tokens - 1) * prompt.size(0) * 1000 / decode_ms,
        "allocated_before_prefill_bytes": before,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--revision", default="main", help="prefer a commit ID for published comparisons")
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 2048, 8192])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2110)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.contexts) < 1 or args.new_tokens < 2 or args.trials < 1 or args.batch < 1:
        parser.error("use positive contexts, trials and batch, plus at least two new tokens")

    try:
        import torch
        import transformers
    except ImportError:
        parser.exit(1, "Install CUDA-enabled PyTorch and Transformers first.\n")
    if not torch.cuda.is_available():
        parser.exit(1, "This model baseline requires a CUDA device.\n")

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float16,
    ).to("cuda").eval()
    config = model.config
    if config.model_type != "qwen2":
        parser.error("this baseline expects a Qwen2-family model")
    if max(args.contexts) + args.new_tokens > config.max_position_embeddings:
        parser.error("prompt plus generated tokens exceeds the configured context length")
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    bytes_per_token = 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * 2
    report = {
        "model": args.model,
        "revision": getattr(config, "_commit_hash", None) or args.revision,
        "cache": "stock FP16",
        "pytorch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed,
        "batch": args.batch,
        "new_tokens": args.new_tokens,
        "dense_fp16_kv_bytes_per_token_per_sequence": bytes_per_token,
        "workload": "fixed-length greedy decoding after synthetic token IDs; no tokenization or quality measurement",
        "records": [],
    }
    with torch.inference_mode():
        for length in args.contexts:
            generator = torch.Generator().manual_seed(args.seed)
            prompt = torch.randint(config.vocab_size, (args.batch, length), generator=generator).to("cuda")
            measure(torch, model, prompt, args.new_tokens)
            records = [measure(torch, model, prompt, args.new_tokens) for _ in range(args.trials)]
            report["records"].append({"context_tokens": length, "trials": records})
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized)
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
