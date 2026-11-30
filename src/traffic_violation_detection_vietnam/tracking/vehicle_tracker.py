from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

# Keep PyTorch initialization before Ultralytics on Windows.
import torch
from ultralytics import YOLO

MOTORCYCLE_CLASS_ID = 3
MOTORCYCLE_CLASS_NAME = "motorcycle"


@dataclass(frozen=True)
class TrackedVehicle:
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class VehicleTrackingResult:
    frame_index: int
    timestamp_ms: float
    tracks: tuple[TrackedVehicle, ...]
    inference_time_ms: float


class VehicleTracker:
    """Stateful motorcycle tracker. Track IDs are scoped to one video session."""

    def __init__(
        self,
        weights_path: str | Path = "models/detection/yolo11n.pt",
        device: str | int | None = None,
        image_size: int = 640,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        tracker_config: str = "bytetrack.yaml",
    ) -> None:
        if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
            raise ValueError("image_size must be a positive integer")

        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")

        if not isinstance(tracker_config, str) or not tracker_config.strip():
            raise ValueError("tracker_config must be a non-empty string")

        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")

        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.tracker_config = tracker_config

        self.model = YOLO(str(self.weights_path))
        self._last_frame_index: int | None = None
        self._last_timestamp_ms: float | None = None

    def update(
        self,
        image: np.ndarray,
        frame_index: int,
        timestamp_ms: float,
    ) -> VehicleTrackingResult:
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")

        if image.size == 0:
            raise ValueError("Input image is empty")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image")

        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")

        if (
            not isinstance(timestamp_ms, (int, float))
            or isinstance(timestamp_ms, bool)
            or not isfinite(timestamp_ms)
            or timestamp_ms < 0
        ):
            raise ValueError("timestamp_ms must be finite and non-negative")

        if self._last_frame_index is not None and frame_index <= self._last_frame_index:
            raise ValueError("frame_index must increase between updates")

        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("timestamp_ms must increase between updates")

        start_time = perf_counter()

        results = self.model.track(
            source=image,
            persist=True,
            tracker=self.tracker_config,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            classes=[MOTORCYCLE_CLASS_ID],
            verbose=False,
        )

        inference_time_ms = (perf_counter() - start_time) * 1000
        tracks: list[TrackedVehicle] = []

        for result in results:
            if result.boxes is None or result.boxes.id is None:
                continue

            for box in result.boxes:
                class_id = int(box.cls[0].item())

                if class_id != MOTORCYCLE_CLASS_ID:
                    continue

                track_id = int(box.id[0].item())
                coordinates = box.xyxy[0].tolist()

                tracks.append(
                    TrackedVehicle(
                        track_id=track_id,
                        bbox_xyxy=tuple(round(float(value), 2) for value in coordinates),
                        confidence=round(float(box.conf[0].item()), 4),
                        class_id=class_id,
                        class_name=MOTORCYCLE_CLASS_NAME,
                    )
                )

        self._last_frame_index = frame_index
        self._last_timestamp_ms = float(timestamp_ms)

        return VehicleTrackingResult(
            frame_index=frame_index,
            timestamp_ms=float(timestamp_ms),
            tracks=tuple(tracks),
            inference_time_ms=round(inference_time_ms, 2),
        )

    def reset(self) -> None:
        """Reset tracker state before processing another video."""
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)

        if trackers:
            for tracker in trackers:
                tracker.reset()

        self._last_frame_index = None
        self._last_timestamp_ms = None
