#!/usr/bin/env python3
"""Convert rosbag event data to event-frame images.

Usage:
    python3 bag_to_event_frames.py /tmp/event_bag /tmp/event_frames --dt 0.05
"""

import argparse
import sys
import os
import numpy as np

import rclpy
from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from stonefish_ros2.msg import EventArray

# Try hardware-accelerated backends
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def main():
    parser = argparse.ArgumentParser(description="Convert rosbag events to images")
    parser.add_argument("bag_path", help="Path to rosbag directory")
    parser.add_argument("out_dir", help="Output directory for images")
    parser.add_argument("--dt", type=float, default=0.05,
                        help="Integration time window in seconds (default: 0.05)")
    parser.add_argument("--topic", default="/bluerov2/event",
                        help="Event topic name (default: /bluerov2/event)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Open rosbag
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=args.bag_path, storage_id="sqlite3"),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )

    # Verify topic exists
    topics = reader.get_all_topics_and_types()
    topic_names = [t.name for t in topics]
    if args.topic not in topic_names:
        print(f"ERROR: topic '{args.topic}' not found in bag. Available: {topic_names}")
        sys.exit(1)

    # Get metadata for resolution
    resolution = None
    for t in topics:
        if t.name == args.topic:
            # Extract resolution from first message if needed
            break

    if not reader.has_next():
        print("ERROR: bag is empty")
        sys.exit(1)

    # Process events
    frame_idx = 0
    t0 = None
    t_frame_start = None
    frame = None  # 2H x W accumulator: upper half = pos, lower half = neg
    pos_count = 0
    neg_count = 0

    print(f"Processing bag: {args.bag_path}")
    print(f"Time window: {args.dt}s")
    print(f"Output dir: {args.out_dir}")

    while reader.has_next():
        topic_name, data, ts_ns = reader.read_next()
        if topic_name != args.topic:
            continue

        msg = deserialize_message(data, EventArray)
        h, w = msg.height, msg.width

        if resolution is None:
            resolution = (h, w)
            frame = np.zeros((h * 2, w), dtype=np.uint16)

        ts_s = ts_ns * 1e-9

        if t0 is None:
            t0 = ts_s
            t_frame_start = ts_s

        # Flush frame if time window passed
        if ts_s - t_frame_start >= args.dt and (pos_count > 0 or neg_count > 0):
            _save_frame(frame, h, w, args.out_dir, frame_idx, t_frame_start - t0,
                        pos_count, neg_count)
            frame.fill(0)
            frame_idx += 1
            pos_count = 0
            neg_count = 0
            t_frame_start = ts_s

        # Accumulate events
        for e in msg.events:
            if e.polarity:
                frame[e.y, e.x] += 1  # positive = top half
                pos_count += 1
            else:
                frame[e.y + h, e.x] += 1  # negative = bottom half
                neg_count += 1

    # Flush last frame
    if pos_count > 0 or neg_count > 0:
        _save_frame(frame, h, w, args.out_dir, frame_idx, t_frame_start - t0,
                    pos_count, neg_count)
        frame_idx += 1

    print(f"Done. {frame_idx} frames saved to {args.out_dir}")


def _save_frame(frame, h, w, out_dir, idx, t, pos_count, neg_count):
    """Save accumulated event frame as an image."""
    # Normalize and convert to 8-bit
    vmax = frame.max()
    if vmax == 0:
        return
    img = (frame.astype(np.float32) / vmax * 255).astype(np.uint8)
    # Apply colormap: positive = red, negative = blue
    pos = img[:h]
    neg = img[h:]

    # Build BGR image
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :, 2] = pos  # Red channel = positive
    bgr[:, :, 0] = neg  # Blue channel = negative

    path = os.path.join(out_dir, f"{idx:06d}.png")
    if HAS_CV2:
        cv2.imwrite(path, bgr)
    elif HAS_PIL:
        # PIL uses RGB order
        rgb = bgr[:, :, ::-1]
        Image.fromarray(rgb).save(path)
    else:
        # Raw numpy fallback
        np.save(os.path.join(out_dir, f"{idx:06d}.npy"), frame)

    if idx % 100 == 0:
        print(f"  frame {idx:6d}  t={t:.2f}s  pos={pos_count}  neg={neg_count}")


if __name__ == "__main__":
    main()
