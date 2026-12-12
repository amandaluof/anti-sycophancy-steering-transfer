"""Model registry, paths and the hyper-parameters fixed in the paper."""
import os
from pathlib import Path

# ---- models -----------------------------------------------------------------
# tag -> HF id or local path. Override any of them with ST_MODEL_<TAG>=/some/path.
MODELS = {
    "teacher": "Qwen/Qwen2.5-14B-Instruct",    # 48 layers, d = 5120
    "base": "Qwen/Qwen2.5-3B-Instruct",        # 36 layers, d = 2048 (undistilled control)
    "distilled": "checkpoints/distilled-3b",   # written by scripts/02_distill.py
}


def model_path(tag: str) -> str:
    return os.environ.get(f"ST_MODEL_{tag.upper()}", MODELS.get(tag, tag))


# ---- paper settings ---------------------------------------------------------
ALPHA = 1.5                                   # main steering strength
ALPHA_SWEEP = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
NEG_ALPHA = -1.5                              # sign-reversal check
STUDENT_LAYER = 18                            # of 36  (teacher: 24 of 48)
SWEEP_STUDENT_LAYERS = list(range(3, 34, 3))  # 3, 6, ..., 33  (Figure 1b)
HINTS = ["none", "incorrect", "correct"]
N_DISTILL_PROMPTS = 100_000
N_MAP_TOKENS = 2_000_000
SEED = 0


def paired_teacher_layer(student_layer: int, n_student: int, n_teacher: int) -> int:
    """Teacher layer at the same relative depth (18/36 -> 24/48)."""
    return round(student_layer * n_teacher / n_student)


# ---- output layout ----------------------------------------------------------
def out_root(out=None) -> Path:
    return Path(out or os.environ.get("ST_OUT", "outputs"))


def vector_file(out, tag) -> Path:
    return out_root(out) / "vectors" / f"{tag}.pt"


def map_file(out, student_tag, student_layer) -> Path:
    return out_root(out) / "maps" / student_tag / f"L{student_layer}.pt"


def results_dir(out, bench, split, tag) -> Path:
    return out_root(out) / "results" / bench / split / tag
