"""SafeConstellations: inference-time trajectory steering for over-refusal reduction.

Reference implementation based on arXiv:2508.11290v1 (Maskey et al., 2025).
"""
from .memory_bank import MemoryBank
from .steering import SafeConstellationsSteerer

__version__ = "0.5.0"
__all__ = [
    "MemoryBank",
    "SafeConstellationsSteerer",
    "abliterate_gguf",
    "compute_refusal_directions",
    "plan_ablation",
    "run_oneshot",
    "TieredGGUF",
    "plan_tiers",
    "gpu_status",
]


def __getattr__(name):  # lazy: GGUF support is optional (pip install gguf)
    if name in ("abliterate_gguf", "compute_refusal_directions", "plan_ablation"):
        from . import gguf_ablation as _g
        return getattr(_g, name)
    if name == "run_oneshot":
        from .gguf_pipeline import run_oneshot
        return run_oneshot
    if name in ("TieredGGUF", "plan_tiers", "gpu_status"):
        from . import vram_runtime as _v
        return getattr(_v, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
