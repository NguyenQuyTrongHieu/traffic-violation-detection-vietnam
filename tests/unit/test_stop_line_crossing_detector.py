import pytest

from traffic_violation_detection_vietnam.tracking.stop_line_crossing_detector import (
    StopLine,
    StopLineCrossingDetector,
)
from traffic_violation_detection_vietnam.tracking.vehicle_tracker import (
    TrackedVehicle,
    VehicleTrackingResult,
)
from traffic_violation_detection_vietnam.violations.red_light_violation_decider import (
    CrossingStatus,
    StopLineCrossingEvent,
)


def make_track(
    y_bottom: float,
    track_id: int = 1,
    class_name: str = "motorcycle",
    class_id: int = 3,
    confidence: float = 0.9,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
) -> TrackedVehicle:
    bbox = bbox_xyxy or (
        90.0,
        y_bottom - 30.0,
        110.0,
        y_bottom,
    )
    return TrackedVehicle(
        track_id=track_id,
        bbox_xyxy=bbox,
        confidence=confidence,
        class_id=class_id,
        class_name=class_name,
    )


def make_result(
    frame_index: int,
    timestamp_ms: float,
    *tracks: TrackedVehicle,
) -> VehicleTrackingResult:
    return VehicleTrackingResult(
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        tracks=tuple(tracks),
        inference_time_ms=10.0,
    )


@pytest.fixture
def detector() -> StopLineCrossingDetector:
    # Vạch ngang y=100.
    # Phía y > 100 là approach side.
    return StopLineCrossingDetector(
        stop_line=StopLine(
            start=(0.0, 100.0),
            end=(200.0, 100.0),
        ),
        approach_side=1,
        deadband_px=5.0,
        max_observation_gap_ms=1000.0,
    )


def test_detects_motorcycle_crossing(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))

    events = detector.update(make_result(1, 100.0, make_track(80.0)))

    assert len(events) == 1
    assert isinstance(events[0], StopLineCrossingEvent)
    assert events[0].track_id == "1"
    assert events[0].vehicle_class == "motorcycle"
    assert events[0].status == CrossingStatus.CROSSED
    assert events[0].timestamp_ms == pytest.approx(50.0)
    assert events[0].confidence == pytest.approx(0.9)


def test_detects_crossing_through_deadband(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))

    # Điểm đại diện nằm trong deadband.
    assert detector.update(make_result(1, 100.0, make_track(100.0))) == []

    events = detector.update(make_result(2, 200.0, make_track(80.0)))

    assert len(events) == 1
    assert events[0].status == CrossingStatus.CROSSED
    assert events[0].timestamp_ms == pytest.approx(100.0)


def test_ignores_motorcycle_moving_in_reverse_direction(detector):
    detector.update(make_result(0, 0.0, make_track(80.0)))

    events = detector.update(make_result(1, 100.0, make_track(120.0)))

    assert events == []


def test_does_not_emit_event_when_track_starts_after_stop_line(detector):
    detector.update(make_result(0, 0.0, make_track(80.0)))

    events = detector.update(make_result(1, 100.0, make_track(60.0)))

    assert events == []


def test_does_not_detect_stationary_track_inside_deadband(detector):
    detector.update(make_result(0, 0.0, make_track(100.0)))

    assert detector.update(make_result(1, 100.0, make_track(101.0))) == []

    assert detector.update(make_result(2, 200.0, make_track(99.0))) == []


def test_long_tracking_gap_produces_not_evaluable(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))

    events = detector.update(make_result(1, 1500.0, make_track(80.0)))

    assert len(events) == 1
    assert events[0].status == CrossingStatus.NOT_EVALUABLE


def test_long_tracking_gap_on_same_side_does_not_emit_event(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))

    events = detector.update(make_result(1, 1500.0, make_track(130.0)))

    assert events == []


def test_ignores_non_motorcycle_tracks(detector):
    person = make_track(
        y_bottom=120.0,
        track_id=10,
        class_name="person",
        class_id=0,
    )
    detector.update(make_result(0, 0.0, person))

    person_after_line = make_track(
        y_bottom=80.0,
        track_id=10,
        class_name="person",
        class_id=0,
    )
    events = detector.update(make_result(1, 100.0, person_after_line))

    assert events == []


def test_does_not_emit_duplicate_event_for_same_track(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))

    first_events = detector.update(make_result(1, 100.0, make_track(80.0)))
    assert len(first_events) == 1

    later_events = detector.update(make_result(2, 200.0, make_track(60.0)))
    assert later_events == []


def test_supports_multiple_motorcycles_in_same_frame(detector):
    first = make_track(120.0, track_id=1)
    second = make_track(130.0, track_id=2)

    detector.update(make_result(0, 0.0, first, second))

    first_after = make_track(80.0, track_id=1)
    second_after = make_track(70.0, track_id=2)

    events = detector.update(make_result(1, 100.0, first_after, second_after))

    assert len(events) == 2
    assert {event.track_id for event in events} == {"1", "2"}
    assert all(event.status == CrossingStatus.CROSSED for event in events)


@pytest.mark.parametrize(
    ("frame_index", "timestamp_ms"),
    [
        (0, 100.0),
        (1, 100.0),
    ],
)
def test_rejects_non_increasing_frame_or_timestamp(
    detector,
    frame_index,
    timestamp_ms,
):
    detector.update(make_result(0, 100.0))

    with pytest.raises(ValueError):
        detector.update(make_result(frame_index, timestamp_ms))


@pytest.mark.parametrize(
    "bbox",
    [
        (10.0, 20.0, 10.0, 30.0),
        (10.0, 30.0, 20.0, 20.0),
        (10.0, 20.0, float("nan"), 30.0),
        (10.0, 20.0, 30.0, float("inf")),
    ],
)
def test_rejects_invalid_bbox(detector, bbox):
    track = make_track(
        y_bottom=120.0,
        bbox_xyxy=bbox,
    )

    with pytest.raises(ValueError):
        detector.update(make_result(0, 0.0, track))


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan"), float("inf"), True],
)
def test_rejects_invalid_track_confidence(detector, confidence):
    track = make_track(
        y_bottom=120.0,
        confidence=confidence,
    )

    with pytest.raises(ValueError):
        detector.update(make_result(0, 0.0, track))


@pytest.mark.parametrize("approach_side", [0, 2, -2, True])
def test_rejects_invalid_approach_side(approach_side):
    with pytest.raises(ValueError):
        StopLineCrossingDetector(
            stop_line=StopLine(
                start=(0.0, 100.0),
                end=(200.0, 100.0),
            ),
            approach_side=approach_side,
        )


def test_rejects_zero_length_stop_line():
    with pytest.raises(ValueError):
        StopLineCrossingDetector(
            stop_line=StopLine(
                start=(100.0, 100.0),
                end=(100.0, 100.0),
            ),
            approach_side=1,
        )


def test_reset_clears_detector_state(detector):
    detector.update(make_result(0, 0.0, make_track(120.0)))
    detector.reset()

    # Có thể bắt đầu lại video từ frame 0.
    events = detector.update(make_result(0, 0.0, make_track(80.0)))

    # Bắt đầu ở phía sau vạch nên không được kết luận crossing.
    assert events == []
