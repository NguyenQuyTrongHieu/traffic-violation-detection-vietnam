from dataclasses import dataclass
from math import hypot, isfinite

from traffic_violation_detection_vietnam.tracking.vehicle_tracker import (
    VehicleTrackingResult,
)
from traffic_violation_detection_vietnam.violations.red_light_violation_decider import (
    CrossingStatus,
    StopLineCrossingEvent,
)


@dataclass(frozen=True)
class StopLine:
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass
class _TrackHistory:
    last_observed_ms: float
    last_nonzero_side: int | None
    last_signed_distance: float | None
    last_nonzero_timestamp_ms: float | None
    last_confidence: float | None
    approach_seen: bool


class StopLineCrossingDetector:
    """Detect motorcycles crossing a configured stop line."""

    def __init__(
        self,
        stop_line: StopLine,
        approach_side: int,
        deadband_px: float = 8.0,
        max_observation_gap_ms: float = 1000.0,
    ) -> None:
        if not isinstance(stop_line, StopLine):
            raise TypeError("stop_line must be a StopLine")

        if (
            isinstance(approach_side, bool)
            or not isinstance(approach_side, int)
            or approach_side not in (-1, 1)
        ):
            raise ValueError("approach_side must be either -1 or 1")

        if (
            not isfinite(deadband_px)
            or deadband_px < 0
            or not isfinite(max_observation_gap_ms)
            or max_observation_gap_ms <= 0
        ):
            raise ValueError("Invalid detector thresholds")

        values = (*stop_line.start, *stop_line.end)
        if not all(isfinite(value) for value in values):
            raise ValueError("Stop-line coordinates must be finite")

        self._x1, self._y1 = stop_line.start
        self._x2, self._y2 = stop_line.end
        self._line_length = hypot(
            self._x2 - self._x1,
            self._y2 - self._y1,
        )
        if self._line_length <= 0:
            raise ValueError("Stop-line endpoints must be different")

        self.approach_side = approach_side
        self.deadband_px = deadband_px
        self.max_observation_gap_ms = max_observation_gap_ms

        self._history: dict[str, _TrackHistory] = {}
        self._last_frame_index: int | None = None
        self._last_timestamp_ms: float | None = None
        self._emitted_track_ids: set[str] = set()

    def reset(self) -> None:
        """Clear all tracking history before processing another video."""
        self._history.clear()
        self._emitted_track_ids.clear()
        self._last_frame_index = None
        self._last_timestamp_ms = None

    def _signed_distance(self, point: tuple[float, float]) -> float:
        px, py = point
        cross = (self._x2 - self._x1) * (py - self._y1) - (self._y2 - self._y1) * (px - self._x1)
        return cross / self._line_length

    def _side(self, distance: float) -> int:
        if distance > self.deadband_px:
            return 1
        if distance < -self.deadband_px:
            return -1
        return 0

    @staticmethod
    def _bottom_center(
        bbox: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, y2

    def _make_event(
        self,
        track_id: str,
        timestamp_ms: float,
        status: CrossingStatus,
        confidence: float,
    ) -> StopLineCrossingEvent:
        return StopLineCrossingEvent(
            track_id=track_id,
            vehicle_class="motorcycle",
            timestamp_ms=timestamp_ms,
            status=status,
            confidence=max(0.0, min(1.0, confidence)),
        )

    def update(
        self,
        result: VehicleTrackingResult,
    ) -> list[StopLineCrossingEvent]:
        if not isinstance(result, VehicleTrackingResult):
            raise TypeError("result must be a VehicleTrackingResult")

        if (
            isinstance(result.frame_index, bool)
            or not isinstance(result.frame_index, int)
            or result.frame_index < 0
        ):
            raise ValueError("frame_index must be a non-negative integer")

        timestamp = result.timestamp_ms
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not isfinite(timestamp)
            or timestamp < 0
        ):
            raise ValueError("timestamp_ms must be finite and non-negative")

        if self._last_frame_index is not None and result.frame_index <= self._last_frame_index:
            raise ValueError("frame_index must increase")

        if self._last_timestamp_ms is not None and timestamp <= self._last_timestamp_ms:
            raise ValueError("timestamp_ms must increase")

        self._last_frame_index = result.frame_index
        self._last_timestamp_ms = float(timestamp)

        events: list[StopLineCrossingEvent] = []

        for track in result.tracks:
            if track.class_name != "motorcycle" or track.track_id is None:
                continue

            track_id = str(track.track_id)
            if track_id in self._emitted_track_ids:
                continue

            bbox = track.bbox_xyxy
            if len(bbox) != 4 or not all(isfinite(v) for v in bbox):
                raise ValueError("Track bbox must contain four finite values")

            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError("Track bbox must have positive dimensions")

            confidence = track.confidence
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError("Track confidence must be between 0 and 1")

            point = self._bottom_center(bbox)
            distance = self._signed_distance(point)
            side = self._side(distance)

            history = self._history.get(track_id)

            if history is None:
                self._history[track_id] = _TrackHistory(
                    last_observed_ms=float(timestamp),
                    last_nonzero_side=side if side else None,
                    last_signed_distance=distance if side else None,
                    last_nonzero_timestamp_ms=float(timestamp) if side else None,
                    last_confidence=float(confidence) if side else None,
                    approach_seen=side == self.approach_side,
                )
                continue

            observation_gap = float(timestamp) - history.last_observed_ms

            if observation_gap > self.max_observation_gap_ms:
                # A track reappearing on the other side cannot prove
                # when or how it crossed the line.
                if history.approach_seen and side == -self.approach_side:
                    events.append(
                        self._make_event(
                            track_id,
                            float(timestamp),
                            CrossingStatus.NOT_EVALUABLE,
                            min(history.last_confidence or 0.0, confidence),
                        )
                    )
                    self._emitted_track_ids.add(track_id)

                self._history[track_id] = _TrackHistory(
                    last_observed_ms=float(timestamp),
                    last_nonzero_side=side if side else None,
                    last_signed_distance=distance if side else None,
                    last_nonzero_timestamp_ms=float(timestamp) if side else None,
                    last_confidence=float(confidence) if side else None,
                    approach_seen=side == self.approach_side,
                )
                continue

            history.last_observed_ms = float(timestamp)

            if side == 0:
                continue

            previous_side = history.last_nonzero_side
            previous_distance = history.last_signed_distance
            previous_time = history.last_nonzero_timestamp_ms
            previous_confidence = history.last_confidence

            if (
                previous_side == self.approach_side
                and side == -self.approach_side
                and previous_distance is not None
                and previous_time is not None
                and previous_confidence is not None
            ):
                crossing_interval = float(timestamp) - previous_time

                if crossing_interval > self.max_observation_gap_ms:
                    event_status = CrossingStatus.NOT_EVALUABLE
                    crossing_time = float(timestamp)
                else:
                    # Linear interpolation estimates the time at which
                    # the representative point crossed the line.
                    ratio = abs(previous_distance) / (abs(previous_distance) + abs(distance))
                    crossing_time = previous_time + ratio * crossing_interval
                    event_status = CrossingStatus.CROSSED

                events.append(
                    self._make_event(
                        track_id,
                        crossing_time,
                        event_status,
                        min(previous_confidence, confidence),
                    )
                )
                self._emitted_track_ids.add(track_id)
                continue

            if side == self.approach_side:
                history.approach_seen = True

            history.last_nonzero_side = side
            history.last_signed_distance = distance
            history.last_nonzero_timestamp_ms = float(timestamp)
            history.last_confidence = float(confidence)

        return events
