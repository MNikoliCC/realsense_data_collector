
#!/usr/bin/env python3
import argparse, os, json, csv, time
from pathlib import Path
import numpy as np
import cv2
import pyrealsense2 as rs

def to_intrinsics_dict(intr):
    return {
        "width": intr.width,
        "height": intr.height,
        "fx": intr.fx,
        "fy": intr.fy,
        "ppx": intr.ppx,
        "ppy": intr.ppy,
        "model": str(intr.model),
        "coeffs": list(intr.coeffs),
        "K": [[intr.fx, 0, intr.ppx],
              [0, intr.fy, intr.ppy],
              [0,       0,       1]],
    }

def extrinsics_to_SE3(ex):
    R = np.array(ex.rotation, dtype=float).reshape(3,3)
    t = np.array(ex.translation, dtype=float).reshape(3,1)
    T = np.eye(4, dtype=float)
    T[:3,:3] = R
    T[:3, 3] = t[:,0]
    return T.tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="realsense_dataset", help="Output folder")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--duration", type=float, default=10.0, help="Seconds to record (0 = infinite until Ctrl+C)")
    ap.add_argument("--save_bag", action="store_true", help="Also record a .bag file for exact replay later")
    args = ap.parse_args()

    out_dir = Path(args.out)
    color_dir = out_dir / "color"
    depth_dir = out_dir / "depth"
    meta_dir  = out_dir / "meta"
    for d in [color_dir, depth_dir, meta_dir]:
        d.mkdir(parents=True, exist_ok=True)

    pipeline = rs.pipeline()
    config = rs.config()

    # Enable color + depth streams
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    # Depth is commonly 16-bit z16
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)

    # Optional .bag recording for perfect replay later
    if args.save_bag:
        bag_path = str(meta_dir / "recording.bag")
        config.enable_record_to_file(bag_path)
        print(f"[i] Also recording to {bag_path}")

    profile = pipeline.start(config)

    # Query sensors / depth scale
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()  # meters per depth unit

    # Intrinsics
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    color_intr = color_stream.get_intrinsics()
    depth_intr = depth_stream.get_intrinsics()

    # Extrinsics (depth->color)
    ex_d2c = depth_stream.get_extrinsics_to(color_stream)

    # Save camera metadata
    camera_meta = {
        "depth_scale_m_per_unit": depth_scale,
        "color_intrinsics": to_intrinsics_dict(color_intr),
        "depth_intrinsics": to_intrinsics_dict(depth_intr),
        "extrinsics_depth_to_color_SE3": extrinsics_to_SE3(ex_d2c),
        "streams": {
            "color": {"width": args.width, "height": args.height, "fps": args.fps, "format": "bgr8"},
            "depth": {"width": args.width, "height": args.height, "fps": args.fps, "format": "z16"},
        },
        "notes": "Depth PNGs are raw 16-bit values. Metric depth (meters) = raw_value * depth_scale_m_per_unit."
    }
    with open(meta_dir / "camera.json", "w") as f:
        json.dump(camera_meta, f, indent=2)

    # Aligner: depth aligned to color
    align_to = rs.stream.color
    align = rs.align(align_to)

    # Prepare timestamps CSV
    ts_file = open(meta_dir / "timestamps.csv", "w", newline="")
    ts_writer = csv.writer(ts_file)
    ts_writer.writerow(["frame_idx", "timestamp_ms"])

    print("[i] Recording... Press Ctrl+C to stop.")
    start_time = time.time()
    idx = 0
    try:
        while True:
            if args.duration > 0 and (time.time() - start_time) >= args.duration:
                break

            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # Retrieve numpy arrays
            color = np.asanyarray(color_frame.get_data())   # HxWx3 uint8 (BGR)
            depth = np.asanyarray(depth_frame.get_data())   # HxW uint16 raw depth

            # Save lossless images
            cv2.imwrite(str(color_dir / f"{idx:06d}.png"), color)        # PNG lossless
            cv2.imwrite(str(depth_dir / f"{idx:06d}.png"), depth)        # 16-bit PNG

            # Save timestamp (ms since device time base)
            ts = depth_frame.get_timestamp()  # milliseconds
            ts_writer.writerow([idx, f"{ts:.3f}"])

            idx += 1
    except KeyboardInterrupt:
        print("
[i] Stopped by user.")
    finally:
        ts_file.close()
        pipeline.stop()

    print(f"[i] Saved {idx} frames to {out_dir}")
    print("[i] Use the loader script to iterate frames or build point clouds in Open3D.")

if __name__ == "__main__":
    main()
