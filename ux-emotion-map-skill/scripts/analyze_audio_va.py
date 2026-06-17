from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

try:
    from scripts.audio_wav2small_model import TARGET_SAMPLE_RATE, load_wav2small
except ImportError:  # pragma: no cover - direct script execution
    from audio_wav2small_model import TARGET_SAMPLE_RATE, load_wav2small

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm"}


def sanitize_filename_component(value: str) -> str:
    import re

    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return sanitized or "result"


def resolve_output_path(output: str | Path | None, source: Path) -> Path:
    if output is None:
        source_name = sanitize_filename_component(source.stem if source.is_file() else source.name)
        return Path("outputs") / source_name / "audio_va.csv"
    output_path = Path(output)
    if output_path.suffix.lower() == ".csv":
        return output_path
    return output_path / "audio_va.csv"


def run_ffmpeg_to_wav(source: Path, wav_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode this audio/video source")
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        str(wav_path),
    ]
    subprocess.run(command, check=True)


def resolve_audio_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Audio source does not exist: {source}")
    files = [
        path
        for path in sorted(source.rglob("*"))
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(f"No audio files found under directory: {source}")
    return files


def load_audio_file(path: Path, temp_dir: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".wav":
        try:
            samples, sample_rate = sf.read(path, always_2d=False)
        except Exception:
            converted = temp_dir / f"{sanitize_filename_component(path.stem)}.wav"
            run_ffmpeg_to_wav(path, converted)
            samples, sample_rate = sf.read(converted, always_2d=False)
    elif suffix in AUDIO_EXTENSIONS or suffix in VIDEO_EXTENSIONS:
        converted = temp_dir / f"{sanitize_filename_component(path.stem)}.wav"
        run_ffmpeg_to_wav(path, converted)
        samples, sample_rate = sf.read(converted, always_2d=False)
    else:
        raise ValueError(f"Unsupported audio/video extension: {path.suffix}")

    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    samples = samples.astype(np.float32, copy=False)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        samples = resample_poly(samples, TARGET_SAMPLE_RATE // divisor, int(sample_rate) // divisor)
        samples = samples.astype(np.float32, copy=False)
    return samples


def load_audio_source(source: Path, temp_dir: Path) -> tuple[np.ndarray, list[str]]:
    files = resolve_audio_files(source)
    chunks = [load_audio_file(path, temp_dir) for path in files]
    return np.concatenate(chunks), [str(path.resolve()) for path in files]


def iter_segments(
    samples: np.ndarray,
    *,
    window_s: float,
    hop_s: float,
    max_segments: int | None,
) -> list[dict[str, Any]]:
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be > 0")
    window = max(1, int(round(window_s * TARGET_SAMPLE_RATE)))
    hop = max(1, int(round(hop_s * TARGET_SAMPLE_RATE)))
    if len(samples) == 0:
        raise ValueError("Audio source is empty")

    starts = list(range(0, max(1, len(samples) - window + 1), hop))
    if not starts or starts[-1] + window < len(samples):
        starts.append(max(0, len(samples) - window))

    segments = []
    seen_starts = set()
    for start in starts:
        if start in seen_starts:
            continue
        seen_starts.add(start)
        end = min(len(samples), start + window)
        segment = samples[start:end]
        if len(segment) == 0:
            continue
        segments.append(
            {
                "segment_idx": len(segments),
                "segment_start_s": start / TARGET_SAMPLE_RATE,
                "segment_end_s": end / TARGET_SAMPLE_RATE,
                "segment_mid_s": ((start + end) / 2) / TARGET_SAMPLE_RATE,
                "duration_s": (end - start) / TARGET_SAMPLE_RATE,
                "rms": float(np.sqrt(np.mean(np.square(segment)))),
                "samples": segment,
            }
        )
        if max_segments is not None and len(segments) >= max_segments:
            break
    return segments


def require_device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(device)


def run_wav2small(
    segments: list[dict[str, Any]],
    *,
    batch_size: int,
    device: torch.device,
    min_rms: float,
) -> None:
    model = load_wav2small(device)
    active = [segment for segment in segments if segment["rms"] >= min_rms]
    for start in range(0, len(active), batch_size):
        batch = active[start : start + batch_size]
        max_len = max(len(item["samples"]) for item in batch)
        padded = np.zeros((len(batch), max_len), dtype=np.float32)
        for idx, item in enumerate(batch):
            samples = item["samples"]
            padded[idx, : len(samples)] = samples
        with torch.no_grad():
            logits = model(torch.from_numpy(padded).to(device)).detach().cpu().numpy()
        logits = np.clip(logits, 0.0, 1.0)
        for segment, values in zip(batch, logits):
            segment["audio_arousal"] = float(values[0])
            segment["audio_dominance"] = float(values[1])
            segment["audio_valence"] = float(values[2])
        processed = min(start + len(batch), len(active))
        print(f"[Audio] processed {processed}/{len(active)} active segments")


def write_audio_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    fields = [
        "segment_idx",
        "segment_start_s",
        "segment_end_s",
        "segment_mid_s",
        "duration_s",
        "rms",
        "audio_valence",
        "audio_arousal",
        "audio_dominance",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            cleaned = {field: row.get(field, "") for field in fields}
            for field in fields:
                if isinstance(cleaned[field], float):
                    cleaned[field] = f"{cleaned[field]:.6f}"
            writer.writerow(cleaned)


def analyze_audio_va(
    audio: str | Path,
    output: str | Path | None = None,
    *,
    window_s: float = 4.0,
    hop_s: float = 2.0,
    min_rms: float = 0.0,
    batch_size: int = 64,
    device: str = "cpu",
    max_segments: int | None = None,
) -> dict[str, Any]:
    source = Path(audio)
    output_path = resolve_output_path(output, source)
    start_time = time.time()
    with tempfile.TemporaryDirectory(prefix="ux_audio_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        samples, source_files = load_audio_source(source, temp_dir)
        segments = iter_segments(samples, window_s=window_s, hop_s=hop_s, max_segments=max_segments)
        run_wav2small(
            segments,
            batch_size=batch_size,
            device=require_device(device),
            min_rms=min_rms,
        )
    for row in segments:
        row.pop("samples", None)
    write_audio_csv(segments, output_path)
    runinfo_path = output_path.with_name(f"{output_path.stem}_runinfo.json")
    runinfo = {
        "source_files": source_files,
        "output_csv": str(output_path.resolve()),
        "runinfo_json": str(runinfo_path.resolve()),
        "model": "audeering/wav2small",
        "sample_rate": TARGET_SAMPLE_RATE,
        "segment_count": len(segments),
        "duration_s": float(segments[-1]["segment_end_s"]) if segments else 0.0,
        "elapsed_s": round(time.time() - start_time, 3),
    }
    with runinfo_path.open("w", encoding="utf-8") as runinfo_file:
        json.dump(runinfo, runinfo_file, ensure_ascii=False, indent=2)
    return runinfo


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze audio valence/arousal with wav2small")
    parser.add_argument("--audio", required=True, help="Audio/video file path or directory of audio chunks")
    parser.add_argument("--output", default=None, help="Output CSV path or directory")
    parser.add_argument("--window-s", type=float, default=4.0)
    parser.add_argument("--hop-s", type=float, default=2.0)
    parser.add_argument("--min-rms", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--max-segments", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = analyze_audio_va(
        args.audio,
        args.output,
        window_s=args.window_s,
        hop_s=args.hop_s,
        min_rms=args.min_rms,
        batch_size=args.batch_size,
        device=args.device,
        max_segments=args.max_segments,
    )
    print(f"[Audio] CSV: {result['output_csv']}")
    print(f"[Audio] runinfo: {result['runinfo_json']}")


if __name__ == "__main__":
    main()

