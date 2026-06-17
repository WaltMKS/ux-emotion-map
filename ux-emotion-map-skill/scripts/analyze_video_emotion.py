from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from facenet_pytorch import MTCNN

MODEL_NAME = "enet_b0_8_va_mtl"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "affectnet_emotions" / "onnx" / f"{MODEL_NAME}.onnx"
EMOTION_CLASSES = [
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
]


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


def preprocess_face(face_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return img.transpose(2, 0, 1)


def bbox_area(box: np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def bbox_center(box: np.ndarray) -> tuple[float, float]:
    return (float(box[0] + box[2]) / 2.0, float(box[1] + box[3]) / 2.0)


def center_distance(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax, ay = bbox_center(box_a)
    bx, by = bbox_center(box_b)
    return math.hypot(ax - bx, ay - by)


def bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x_left = max(float(box_a[0]), float(box_b[0]))
    y_top = max(float(box_a[1]), float(box_b[1]))
    x_right = min(float(box_a[2]), float(box_b[2]))
    y_bottom = min(float(box_a[3]), float(box_b[3]))
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    union = bbox_area(box_a) + bbox_area(box_b) - intersection
    return float(intersection / union) if union > 0 else 0.0


def select_primary_face_index(boxes: np.ndarray, previous_box: np.ndarray | None = None) -> int:
    if len(boxes) == 1:
        return 0
    if previous_box is None:
        return int(np.argmax([bbox_area(box) for box in boxes]))
    overlaps = [(idx, bbox_iou(box, previous_box), bbox_area(box)) for idx, box in enumerate(boxes)]
    positive = [item for item in overlaps if item[1] > 0]
    if positive:
        positive.sort(key=lambda item: (item[1], item[2]), reverse=True)
        return positive[0][0]
    distances = [(idx, center_distance(box, previous_box), bbox_area(box)) for idx, box in enumerate(boxes)]
    distances.sort(key=lambda item: (item[1], -item[2]))
    return distances[0][0]


def detect_faces(frame_rgb: np.ndarray, mtcnn: MTCNN, min_prob: float = 0.9) -> tuple[list[np.ndarray], np.ndarray]:
    boxes, probs = mtcnn.detect(frame_rgb, landmarks=False)
    if boxes is None or probs is None:
        return [], np.empty((0, 4))
    boxes = np.asarray(boxes, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    if probs.ndim == 0:
        probs = probs.reshape(1)
    valid_mask = np.isfinite(probs) & (probs >= min_prob)
    boxes = boxes[valid_mask]
    if boxes.size == 0:
        return [], np.empty((0, 4))

    h, w = frame_rgb.shape[:2]
    faces: list[np.ndarray] = []
    filtered_boxes: list[np.ndarray] = []
    for bbox in boxes:
        x1, y1, x2, y2 = bbox.astype(int)[0:4]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            faces.append(frame_rgb[y1:y2, x1:x2, :])
            filtered_boxes.append(np.array([x1, y1, x2, y2], dtype=float))
    if not faces:
        return [], np.empty((0, 4))
    return faces, np.asarray(filtered_boxes, dtype=float)


class VisualEmotionRecognizer:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Visual model not found: {model_path}")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, faces_rgb: list[np.ndarray]) -> tuple[list[str], np.ndarray]:
        batch = np.stack([preprocess_face(face) for face in faces_rgb], axis=0).astype(np.float32)
        outputs = self.session.run(None, {self.input_name: batch})[0]
        emotion_scores = softmax(outputs[:, : len(EMOTION_CLASSES)])
        combined = np.concatenate([emotion_scores, outputs[:, -2:]], axis=1)
        preds = np.argmax(emotion_scores, axis=1)
        return [EMOTION_CLASSES[int(pred)] for pred in preds], combined


def resolve_output_path(output: str | Path | None, source: Path) -> Path:
    if output is None:
        return Path("outputs") / source.stem / "visual_emotion.csv"
    output_path = Path(output)
    if output_path.suffix.lower() == ".csv":
        return output_path
    return output_path / "visual_emotion.csv"


def analyze_video_emotion(
    video: str | Path,
    output: str | Path | None = None,
    *,
    sample_every_s: float = 2.0,
    min_face_prob: float = 0.9,
    max_frames: int | None = None,
) -> dict[str, Any]:
    video_path = Path(video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    output_path = resolve_output_path(output, video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_step = max(1, int(round(sample_every_s * fps))) if fps > 0 else 1

    mtcnn = MTCNN(keep_all=True, device="cpu")
    recognizer = VisualEmotionRecognizer()
    previous_primary_box: np.ndarray | None = None
    rows: list[dict[str, Any]] = []
    frame_idx = 0
    sampled_frames = 0
    multi_face_frames = 0
    start_time = time.time()

    print(f"[Visual] video={video_path}")
    print(f"[Visual] fps={fps:.3f}, total_frames={total_frames}, frame_step={frame_step}")
    while cap.isOpened():
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue
        timestamp_s = frame_idx / fps if fps > 0 else float(sampled_frames * sample_every_s)
        sampled_frames += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces, boxes = detect_faces(frame_rgb, mtcnn, min_prob=min_face_prob)
        if len(faces) > 1:
            multi_face_frames += 1
        if faces:
            selected_idx = select_primary_face_index(boxes, previous_primary_box)
            previous_primary_box = boxes[selected_idx]
            emotions, scores = recognizer.predict([faces[selected_idx]])
            row = {
                "frame_idx": frame_idx,
                "timestamp_s": f"{timestamp_s:.3f}",
                "face_idx": 0,
                "emotion": emotions[0],
            }
            for idx, class_name in enumerate(EMOTION_CLASSES):
                row[f"score_{class_name}"] = f"{scores[0, idx]:.6f}"
            row["valence"] = f"{scores[0, -2]:.6f}"
            row["arousal"] = f"{scores[0, -1]:.6f}"
            rows.append(row)
        if max_frames is not None and sampled_frames >= max_frames:
            break
        if sampled_frames % 20 == 0:
            print(f"[Visual] sampled {sampled_frames}, face rows {len(rows)}")
        frame_idx += 1
    cap.release()

    fields = ["frame_idx", "timestamp_s", "face_idx", "emotion"]
    fields += [f"score_{class_name}" for class_name in EMOTION_CLASSES]
    fields += ["valence", "arousal"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    runinfo_path = output_path.with_name(f"{output_path.stem}_runinfo.json")
    runinfo = {
        "video_path": str(video_path.resolve()),
        "output_csv": str(output_path.resolve()),
        "runinfo_json": str(runinfo_path.resolve()),
        "model": MODEL_NAME,
        "sample_every_s": sample_every_s,
        "min_face_prob": min_face_prob,
        "video_fps": fps,
        "video_total_frames": total_frames,
        "video_duration_s": total_frames / fps if fps > 0 else None,
        "sampled_frames": sampled_frames,
        "face_rows": len(rows),
        "multi_face_frames": multi_face_frames,
        "elapsed_s": round(time.time() - start_time, 3),
    }
    with runinfo_path.open("w", encoding="utf-8") as runinfo_file:
        json.dump(runinfo, runinfo_file, ensure_ascii=False, indent=2)
    print(f"[Visual] CSV: {output_path}")
    return runinfo


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze visual VA and discrete emotion")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--sample-every-s", type=float, default=2.0)
    parser.add_argument("--min-face-prob", type=float, default=0.9)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    analyze_video_emotion(
        args.video,
        args.output,
        sample_every_s=args.sample_every_s,
        min_face_prob=args.min_face_prob,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()

