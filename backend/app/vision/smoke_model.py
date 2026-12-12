"""Run the installed external drone model on a blank frame or local video."""

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from app.models.schemas import Settings
from app.utils.logging import EventLog
from app.vision.detector import ModelManager
from app.vision.download_model import MODEL_FILENAME


def _arguments():
    parser = argparse.ArgumentParser(
        description="Smoke-test the pinned YOLOv11s drone model on local input."
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Optional local video path. Omit to use a blank synthetic frame.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Maximum video frames to measure after warm-up (default: 30).",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    args = parser.parse_args()
    if not 1 <= args.frames <= 300:
        parser.error("--frames must be between 1 and 300")
    return args


def _validate(detections, allowed_ids):
    for detection in detections:
        if (
            detection.class_id not in allowed_ids
            or detection.class_name != "drone"
            or not 0 <= detection.confidence <= 1
            or len(detection.bbox) != 4
            or not np.isfinite(detection.bbox).all()
            or detection.bbox[2] <= detection.bbox[0]
            or detection.bbox[3] <= detection.bbox[1]
        ):
            raise RuntimeError("The detector returned an invalid detection record")


def run(video: Path | None, frame_limit: int, device: str) -> dict:
    manager = ModelManager(EventLog())
    manager.load(MODEL_FILENAME, device)
    settings = Settings()
    capture = None

    if video is None:
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        width = height = 640
        source_fps = None
        source_label = "blank synthetic frame"
    else:
        if not video.is_file():
            raise ValueError(f"Video does not exist: {video}")
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open local video: {video}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = capture.get(cv2.CAP_PROP_FPS) or None
        ok, warmup = capture.read()
        if not ok:
            capture.release()
            raise ValueError("The local video contains no readable frames")
        warmup_result = manager.detect(warmup, settings)
        _validate(warmup_result, manager.allowed_ids)
        source_label = str(video)

    if video is None:
        _validate(manager.detect(frame, settings), manager.allowed_ids)

    latencies = []
    detections_seen = 0
    try:
        # The model-load warm-up (and the local-video warm-up above) is excluded.
        for index in range(frame_limit if video is not None else 1):
            if video is None:
                frame_to_measure = frame
            else:
                ok, frame_to_measure = capture.read()
                if not ok:
                    break
            begin = time.perf_counter()
            detections = manager.detect(frame_to_measure, settings)
            latencies.append((time.perf_counter() - begin) * 1000)
            _validate(detections, manager.allowed_ids)
            detections_seen += len(detections)
    finally:
        if capture is not None:
            capture.release()

    result = {
        "model": MODEL_FILENAME,
        "source": source_label,
        "resolution": f"{width}x{height}",
        "source_fps": source_fps,
        "device": manager.device.upper(),
        "class_ids": sorted(manager.allowed_ids),
        "class_names": manager.names,
        "frames_measured": len(latencies),
        "mean_inference_latency_ms": round(statistics.mean(latencies), 3)
        if latencies
        else None,
        "supported_class_present": detections_seen > 0,
        "detections_seen": detections_seen,
    }
    return result


def main() -> int:
    args = _arguments()
    try:
        print(json.dumps(run(args.video, args.frames, args.device), indent=2))
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Model smoke test failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
