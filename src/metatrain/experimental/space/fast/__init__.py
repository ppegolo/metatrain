"""Fast inference and training paths for SPACE (Triton kernels, not
TorchScript-compatible). Triton is only needed here, and is not a dependency of the
architecture."""

try:
    import triton  # noqa: F401
except ImportError as e:
    raise ImportError(
        "The fast path of SPACE needs Triton, which is not installed. "
        "Please install it with `pip install triton`."
    ) from e
