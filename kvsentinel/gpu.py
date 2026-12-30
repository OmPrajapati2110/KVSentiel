"""Build the optional CUDA extension on the NVIDIA development machine."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def extension():
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, load
    except ImportError as error:
        raise RuntimeError("install CUDA-enabled PyTorch and ninja first") from error
    if not torch.cuda.is_available() or CUDA_HOME is None:
        raise RuntimeError("CUDA requires an NVIDIA GPU, CUDA-enabled PyTorch, and nvcc")
    source = Path(__file__).resolve().parent / "csrc"
    return load(
        name="kvsentinel_codec",
        sources=[str(source / "bindings.cpp"), str(source / "codec.cu")],
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2"],
    )
