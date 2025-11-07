
# RealSense Dataset Scripts

This folder contains scripts for recording and replaying data from a RealSense camera.

## Scripts:

### 1. `record_realsense_dataset.py`
This script is used to record color and depth images from a RealSense camera. The script will also create a `timestamps.csv` file that contains the timestamp for each frame. The following arguments are available:

- `--out`: Path to the output folder where images will be saved.
- `--fps`: Frames per second for the camera.
- `--width`: Width of the images.
- `--height`: Height of the images.
- `--duration`: Duration to record in seconds (default is unlimited).
- `--save_bag`: If specified, also records the data in a `.bag` file for exact replay.

### 2. `replay_rgbd.py`
This script is used to replay the recorded RGB and depth images. The RGB images are displayed in one window, and the depth images are shown in a colormap format in another window. The replay is synchronized using the timestamps in `timestamps.csv`. The following arguments are available:

- `--dataset`: Path to the folder containing the dataset.

## Requirements:
- Python 3.6+
- OpenCV
- Open3D (for point cloud visualization)
- Pyrealsense2 (for working with RealSense cameras)

To install the required dependencies, run:

```
pip install pyrealsense2 opencv-python open3d
```

## Running the Scripts:

### To record data:
```bash
python3 record_realsense_dataset.py --out my_dataset --fps 30 --width 640 --height 480 --duration 60 --save_bag
```

### To replay data:
```bash
python3 replay_rgbd.py --dataset /path/to/realsense_dataset
```

This will show the RGB and depth frames.
