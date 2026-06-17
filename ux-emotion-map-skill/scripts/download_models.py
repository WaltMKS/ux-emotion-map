from __future__ import annotations

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

try:
    from scripts.audio_wav2small_model import WAV2SMALL_MODEL_ID, load_wav2small
except ImportError:  # pragma: no cover
    from audio_wav2small_model import WAV2SMALL_MODEL_ID, load_wav2small

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VISUAL_MODEL = PROJECT_ROOT / "models" / "affectnet_emotions" / "onnx" / "enet_b0_8_va_mtl.onnx"
WAV2SMALL_LOCAL = PROJECT_ROOT / "models" / "audio_emotion" / "wav2small"


def check_visual_model() -> None:
    if not VISUAL_MODEL.is_file():
        raise FileNotFoundError(f"Visual model is missing: {VISUAL_MODEL}")
    print(f"[OK] Visual model: {VISUAL_MODEL}")


def ensure_wav2small() -> None:
    WAV2SMALL_LOCAL.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=WAV2SMALL_MODEL_ID,
        local_dir=str(WAV2SMALL_LOCAL),
        local_dir_use_symlinks=False,
    )
    print(f"[OK] wav2small files: {WAV2SMALL_LOCAL}")
    device = torch.device("cpu")
    _model = load_wav2small(device)
    print("[OK] wav2small can be loaded from the local Skill package")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check and pre-load models for the UX emotion map Skill")
    return parser


def main() -> None:
    build_arg_parser().parse_args()
    check_visual_model()
    ensure_wav2small()


if __name__ == "__main__":
    main()
