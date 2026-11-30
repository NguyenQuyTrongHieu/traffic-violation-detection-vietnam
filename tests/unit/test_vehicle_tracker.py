from types import SimpleNamespace

import numpy as np
import pytest
import torch

from traffic_violation_detection_vietnam.tracking import vehicle_tracker as tracker_module


class FakeByteTracker:
    def __init__(self):
        self.reset_called = False

    def reset(self):
        self.reset_called = True


class FakeModel:
    def __init__(self):
        self.predict_kwargs = None
        self.predictor = SimpleNamespace(trackers=[FakeByteTracker()])

    def track(self, **kwargs):
        self.predict_kwargs = kwargs

        boxes = [
            SimpleNamespace(
                cls=[torch.tensor(3)],
                id=[torch.tensor(7)],
                conf=[torch.tensor(0.91)],
                xyxy=[torch.tensor([10.0, 20.0, 100.0, 150.0])],
            ),
            SimpleNamespace(
                cls=[torch.tensor(0)],
                id=[torch.tensor(8)],
                conf=[torch.tensor(0.95)],
                xyxy=[torch.tensor([120.0, 20.0, 200.0, 180.0])],
            ),
        ]

        return [SimpleNamespace(boxes=FakeBoxes(boxes))]


class FakeBoxes:
    def __init__(self, boxes):
        self._boxes = boxes
        self.id = torch.tensor([7, 8])

    def __iter__(self):
        return iter(self._boxes)


def create_tracker(monkeypatch, tmp_path):
    weights_path = tmp_path / "yolo11n.pt"
    weights_path.touch()

    fake_model = FakeModel()
    monkeypatch.setattr(tracker_module, "YOLO", lambda _: fake_model)

    tracker = tracker_module.VehicleTracker(
        weights_path=weights_path,
        device="cpu",
    )
    return tracker, fake_model


def test_tracker_returns_motorcycle_with_track_id(monkeypatch, tmp_path):
    tracker, fake_model = create_tracker(monkeypatch, tmp_path)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    result = tracker.update(image, frame_index=0, timestamp_ms=0.0)

    assert len(result.tracks) == 1
    assert result.tracks[0].track_id == 7
    assert result.tracks[0].class_name == "motorcycle"
    assert result.tracks[0].class_id == 3
    assert result.tracks[0].bbox_xyxy == (10.0, 20.0, 100.0, 150.0)
    assert result.frame_index == 0
    assert result.timestamp_ms == 0.0
    assert result.inference_time_ms >= 0
    assert fake_model.predict_kwargs["persist"] is True
    assert fake_model.predict_kwargs["classes"] == [3]


def test_tracker_accepts_increasing_frames(monkeypatch, tmp_path):
    tracker, _ = create_tracker(monkeypatch, tmp_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    first = tracker.update(image, 0, 0.0)
    second = tracker.update(image, 1, 100.0)

    assert first.frame_index == 0
    assert second.frame_index == 1


@pytest.mark.parametrize("frame_index", [-1, 1.5, True])
def test_tracker_rejects_invalid_frame_index(monkeypatch, tmp_path, frame_index):
    tracker, _ = create_tracker(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="frame_index"):
        tracker.update(
            np.zeros((100, 100, 3), dtype=np.uint8),
            frame_index,
            0.0,
        )


@pytest.mark.parametrize("timestamp_ms", [-1, float("nan"), float("inf"), True])
def test_tracker_rejects_invalid_timestamp(monkeypatch, tmp_path, timestamp_ms):
    tracker, _ = create_tracker(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="timestamp_ms"):
        tracker.update(
            np.zeros((100, 100, 3), dtype=np.uint8),
            0,
            timestamp_ms,
        )


def test_tracker_rejects_non_increasing_frame_index(monkeypatch, tmp_path):
    tracker, _ = create_tracker(monkeypatch, tmp_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    tracker.update(image, 2, 100.0)

    with pytest.raises(ValueError, match="frame_index must increase"):
        tracker.update(image, 2, 200.0)


def test_tracker_rejects_non_increasing_timestamp(monkeypatch, tmp_path):
    tracker, _ = create_tracker(monkeypatch, tmp_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    tracker.update(image, 0, 100.0)

    with pytest.raises(ValueError, match="timestamp_ms must increase"):
        tracker.update(image, 1, 100.0)


def test_tracker_reset_clears_state_and_tracker(monkeypatch, tmp_path):
    tracker, fake_model = create_tracker(monkeypatch, tmp_path)
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    tracker.update(image, 10, 500.0)
    tracker.reset()

    assert fake_model.predictor.trackers[0].reset_called is True

    # A new video can start again from frame zero.
    result = tracker.update(image, 0, 0.0)
    assert result.frame_index == 0


def test_tracker_rejects_missing_weights(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="Model weights not found"):
        tracker_module.VehicleTracker(
            weights_path=tmp_path / "missing.pt",
            device="cpu",
        )


def test_tracker_rejects_empty_image(monkeypatch, tmp_path):
    tracker, _ = create_tracker(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="empty"):
        tracker.update(np.array([]), 0, 0.0)


def test_tracker_rejects_invalid_image_shape(monkeypatch, tmp_path):
    tracker, _ = create_tracker(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="3-channel BGR"):
        tracker.update(np.zeros((100, 100), dtype=np.uint8), 0, 0.0)
