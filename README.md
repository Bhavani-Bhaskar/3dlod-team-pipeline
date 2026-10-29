# 3DLOD: on-demand team review and KITTI-style dataset

For browser account management, frame locks, bulk editing and setup, start with
[TEAM_SETUP.md](TEAM_SETUP.md). See [POINTPILLARS.md](POINTPILLARS.md) for training integration.
The local Pedestrian-only PointPillars prototype and administrator training panel are documented in [TRAINING.md](TRAINING.md).
For six-computer review packages and safe result merging, see [DISTRIBUTED_TEAM.md](DISTRIBUTED_TEAM.md).

**For the new on-demand multi-user workflow, follow [TEAM_SETUP.md](TEAM_SETUP.md).**
It adds recording selection, nearest camera images, accounts, claims, versioned
saves and free temporary HTTPS sharing. The instructions below describe the older
offline batch/single-user workflow, which remains available.


Every proposed box defaults to **Pedestrian**. The available labels are
**Pedestrian, Car, Bikes, Trees**. This is your requested labeling
default, not automatic semantic recognition. Nothing is validated automatically.

## Install and run manually

Open a terminal in this code directory (or extract the ZIP and enter its
`3dlod_pipeline` directory). Use Python 3.10 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m auto_labeling run-all \
  /home/bhaskar/robot_ws/src/3DLOD/Data \
  --config configs/recording_0.json \
  --output outputs/all_mcap

.venv/bin/python -m auto_labeling review outputs/all_mcap --port 8766
```

Open **http://127.0.0.1:8766/**. Keep the review terminal running. If an older server
occupies that port, stop it or choose `--port 8767` and open the corresponding URL.

The batch command includes the **13 original MCAP files (4,460 LiDAR frames)**.
`_10_filtered.mcap` is always excluded; the file itself is not deleted.

All frames are processed by default. For a short trial, add `--limit-per-file 5`.
Files are processed sequentially in natural filename order. The combined reviewer
uses unique six-digit frame IDs and records each source file/frame. Tracking resets
at each file boundary. Source MCAPs are never modified. Existing output directories
are not overwritten; choose a new one for a new run. Failed runs preserve completed
segments, but automatic resume is not implemented.

## Validate each frame

1. Choose a frame and box; inspect using Top, Side, 3D and Focus box.
2. Edit center XYZ, length, width, height and yaw as necessary. Distances are meters;
   the editor shows degrees and stores radians.
3. Keep **Pedestrian**, or change the class (for example to **Car**).
4. Accept or reject each box. Add missed objects with **Add missed object**. To split
   or merge proposals, reject the originals and add corrected replacements.
5. **Save review** saves partial work. After checking every proposal and looking for
   missed objects, choose **Mark frame fully reviewed**.
6. Continue through the frames. The source filename appears in the header. Saved
   reviews persist across server restarts.

Only accepted boxes from fully reviewed frames enter the exported dataset.
Unfinished frames are excluded; rejected boxes remain in the audit record.

## Export KITTI-style data

After reviewing frames, run in another terminal:

```bash
.venv/bin/python -m auto_labeling export-kitti outputs/all_mcap \
  --destination outputs/kitti_all_mcap --split train
```

The exporter rereads each source MCAP for rectified camera images, CameraInfo and
LiDAR-to-camera transforms. Keep those source files available. It requires matching
images within 100 ms and valid calibration; missing data causes an explicit error.
Use `--max-image-delta-ms` only after checking synchronization. `--mcap` can override
the source location for a single-file run, not a multi-file collection.

```text
outputs/kitti_all_mcap/
  training/
    velodyne/000000.bin
    label_2/000000.txt
    calib/000000.txt
    image_2/000000.png
  ImageSets/
    train.txt
    val.txt
    trainval.txt
    test.txt
  review_metadata/
  dataset.json
```

Each `.bin` contains little-endian float32 `x,y,z,intensity`. Each label row has
15 KITTI fields:

```text
type truncation occlusion alpha left top right bottom height width length x y z rotation_y
```

KITTI XYZ is the **bottom center in rectified camera coordinates**, dimensions are
**height,width,length**, and rotation is around camera Y. The exporter converts
from the reviewer's geometric-center LiDAR boxes and yaw. It does not merely rename
LiDAR coordinates. Calibration maps the exact processing frame used by the `.bin`.

Ground points are retained in the exported cloud; ground removal is for proposal
creation only. Range/ROI/vehicle-excluded points are omitted. Missing or nonfinite
intensity is stored as zero. `review_metadata` preserves original LiDAR box geometry,
track IDs, source-file/frame mappings and image synchronization differences.

## PointPillars / OpenPCDet settings

This is a custom **KITTI-style** dataset, not official KITTI ground truth. Run your
PointPillars implementation's dataset-info/ground-truth-database preparation step
before training. For OpenPCDet's LiDAR-only KITTI loader:

- Set `CLASS_NAMES` to your validated classes, e.g. Pedestrian and Car. Use the same
  classes for info generation, model configuration and database sampling.
- Use `FOV_POINTS_ONLY: False` to retain all LiDAR points/objects.
- Use `filter_by_difficulty: []` in database preparation. Occlusion is **3 (unknown)**,
  since no camera-occlusion annotation was requested; stock KITTI difficulty filters
  may otherwise discard the objects from database sampling.
- Configure point-cloud range, voxel size and class anchors for your dataset.
- Only `P2` is a real camera projection. Unused P0/P1/P3 slots are zero. No IMU
  extrinsic is fabricated.
- Image rectangles are projected cuboid extents, not human-reviewed 2D labels.
  Accepted boxes outside the camera view keep their 3D coordinates with unavailable
  2D fields `-1`, explicitly recorded in metadata. Use the LiDAR-only path with
  corresponding filters disabled; these are not valid 2D evaluation annotations.
- Official KITTI easy/moderate/hard evaluation requires additional visibility and
  occlusion annotations; do not interpret the current export as that ground truth.

The default export places reviewed frames in `train`; val/test lists are empty.
Use independent recordings for evaluation, not random adjacent frames or filtered
copies. `--split val` exports a validation partition. Merging independent exports
requires deliberate frame-ID remapping to avoid collisions.

References:
https://www.cvlibs.net/datasets/kitti/eval_object.php
https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/datasets/kitti/kitti_dataset.py

## Other commands

```bash
# Inspect or process one recording
.venv/bin/python -m auto_labeling inspect /path/to/recording.mcap
.venv/bin/python -m auto_labeling run /path/to/recording.mcap \
  --config configs/recording_0.json --output outputs/one_file

# Apply Pedestrian to untouched unknown proposals in an older run;
# saved human reviews remain unchanged
.venv/bin/python -m auto_labeling set-default-class outputs/recording_0 --class-name Pedestrian

# Native JSON/NPZ export remains available
.venv/bin/python -m auto_labeling export outputs/all_mcap --destination outputs/verified_json

# Tests
.venv/bin/python -m unittest discover -s tests -v
node tests/test_review_ui.cjs
```

Settings and supported classes are in `configs/`. When multiple point-cloud topics
exist, select one using `--topic /point_cloud_raw`. Default stride is 1 (every frame).

`auto_labeling/` contains decoding, preprocessing, constrained RANSAC, adaptive
DBSCAN, PCA box fitting, recorded-TF motion compensation, tracking, the review
server, batch runner and KITTI exporter. No pretrained model or ROS installation
is required.

Sensor ROI, ground settings and vehicle mask are preliminary. Sparse objects may
be missed or undersized; nearby objects may merge; road remnants may produce false
boxes. Quality scores and track IDs are provisional. There is no per-point deskew.
KITTI export rejects transforms requiring cuboid roll/pitch because its box format
represents yaw only. Review on localhost before using the data for training.

Python tests cover decoding, geometry, tracking, review gates, team concurrency and KITTI coordinate
conversion. JavaScript tests use a mocked DOM and do not replace visual browser
verification. Browser automation was unavailable in the authoring environment.
