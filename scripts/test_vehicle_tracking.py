from collections import Counter
from pathlib import Path

from traffic_violation_detection_vietnam.tracking.vehicle_tracker import VehicleTracker
from traffic_violation_detection_vietnam.video.video_frame_extractor import (
    VideoFrameExtractor,
)


def main():
    video_path = Path("scripts/data_test/detect_red_light.mp4")

    extractor = VideoFrameExtractor(sampling_fps=10.0)
    metadata = extractor.get_metadata(video_path)

    tracker = VehicleTracker()
    tracker.reset()

    track_observations = Counter()
    processed_frames = 0
    total_inference_time_ms = 0.0

    print(
        f"Video: {metadata.width}x{metadata.height}, "
        f"source FPS: {metadata.fps:.2f}, "
        f"tracking FPS: {metadata.effective_sampling_fps:.2f}"
    )

    for frame in extractor.iter_frames(video_path):
        result = tracker.update(
            image=frame.image,
            frame_index=frame.frame_index,
            timestamp_ms=frame.timestamp_ms,
        )

        processed_frames += 1
        total_inference_time_ms += result.inference_time_ms

        track_ids = []

        for vehicle in result.tracks:
            track_observations[vehicle.track_id] += 1
            track_ids.append(vehicle.track_id)

        if processed_frames <= 10:
            print(
                f"frame={result.frame_index:4d} | "
                f"time={result.timestamp_ms:8.1f} ms | "
                f"tracks={track_ids}"
            )

    average_inference_ms = total_inference_time_ms / processed_frames if processed_frames else 0.0

    print("\n=== Tracking Summary ===")
    print(f"Frames processed: {processed_frames}")
    print(f"Unique track IDs: {len(track_observations)}")
    print(f"Track observations: {sum(track_observations.values())}")
    print(f"Average inference: {average_inference_ms:.2f} ms/frame")
    print(f"Track observation counts: {dict(track_observations)}")

    tracker.reset()


if __name__ == "__main__":
    main()
