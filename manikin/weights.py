"""The SAM 3D Body checkpoint manikin uses, and where to get it.

Kept apart from `sam_backend` so `serve` can check it without importing torch.
"""

from pathlib import Path

BACKEND_NAME = "sam-3d-body-vith"
HF_REPO = "facebook/sam-3d-body-vith"
HF_REVISION = "f7f4ba4f67739e297f291639afb7c59041745367"
MODEL_FILES = ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt")


def missing_weights_error(model_dir: Path) -> str | None:
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if not missing:
        return None
    return (
        f"SAM 3D Body weights are missing from {model_dir} ({', '.join(missing)}).\n"
        f"Request access at https://huggingface.co/{HF_REPO}, then download them "
        "(see 'Model weights' in the README):\n"
        f"  hf download {HF_REPO} --revision {HF_REVISION} --local-dir {model_dir}"
    )
