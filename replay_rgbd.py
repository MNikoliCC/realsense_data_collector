import os
import csv
import cv2
import numpy as np
from pathlib import Path
import argparse

# --------------------- Argument Parsing ---------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="realsense_dataset", 
                        help="Path to dataset folder")  # Default folder name if not provided
    args = parser.parse_args()
    return args

# ------------------ Function to apply depth colormap ------------------
def apply_colormap_to_depth(depth_u16, min_m, max_m):
    # Normalize the depth values to 0-255
    depth_m = depth_u16.astype(np.float32) * 0.001  # Convert from mm to meters
    depth_m = np.clip(depth_m, min_m, max_m)
    norm = (depth_m - min_m) / (max_m - min_m)
    gray8 = (norm * 255).astype(np.uint8)
    color_depth = cv2.applyColorMap(gray8, cv2.COLORMAP_JET)
    return color_depth

# ------------------ Main Script ------------------
def main():
    # Parse arguments
    args = parse_args()

    dataset_dir = Path(args.dataset)  # Get the dataset directory from argument

    # Paths to the color and depth directories
    color_dir = dataset_dir / "color"
    depth_dir = dataset_dir / "depth"
    timestamps_file = dataset_dir / "meta/timestamps.csv"

    # Read timestamps from the CSV file
    timestamps = {}
    with open(timestamps_file, "r") as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            frame_idx = int(row[0])
            timestamp = float(row[1])
            timestamps[frame_idx] = timestamp

    # Replay the frames
    frame_idx = 0
    while True:
        # Load the RGB and depth images
        color_img_path = color_dir / f"{frame_idx:06d}.png"
        depth_img_path = depth_dir / f"{frame_idx:06d}.png"

        if not color_img_path.exists() or not depth_img_path.exists():
            break  # No more frames to replay

        color_img = cv2.imread(str(color_img_path))
        depth_img = cv2.imread(str(depth_img_path), cv2.IMREAD_UNCHANGED)

        # Convert depth image to a colormap
        depth_min = 0.2  # Minimum depth value for visualization
        depth_max = 3.0  # Maximum depth value for visualization
        depth_color = apply_colormap_to_depth(depth_img, depth_min, depth_max)

        # Display the images
        cv2.imshow("RGB Image", color_img)
        cv2.imshow("Depth Image (Colormap)", depth_color)

        # Wait for the appropriate amount of time based on the timestamp difference
        if frame_idx > 0:
            prev_timestamp = timestamps[frame_idx - 1]
            curr_timestamp = timestamps[frame_idx]
            delay = curr_timestamp - prev_timestamp  # Delay based on timestamp difference
            if delay > 0:
                cv2.waitKey(int(delay * 1000))  # Convert seconds to milliseconds
            else:
                cv2.waitKey(1)  # If delay is zero or negative, show as fast as possible

        frame_idx += 1

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

