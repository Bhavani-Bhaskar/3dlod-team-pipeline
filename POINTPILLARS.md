# Using the export with PointPillars

The output is KITTI-style data, not a pretrained-model prediction file. Training
is maintained separately under `/home/bhaskar/Desktop/3dlod_team_pipeline/training`;
the annotation website does not start or manage model runs. The notes below still
apply when moving the dataset to OpenPCDet or another production framework.

## Data path

1. Review a frame, correct all boxes, accept correct objects, delete/reject others,
   and mark the entire frame fully reviewed.
2. `team-export` snapshots saved SQLite annotations. It writes only accepted objects
   from fully reviewed frames; a reviewed frame with no accepted objects is a valid
   negative example. Pending frames are excluded.
3. `training/velodyne/<id>.bin` contains float32 x,y,z,intensity points in the configured
   LiDAR processing frame. Ground points retained by preprocessing are included.
4. `training/label_2/<id>.txt` contains the class, image metadata, dimensions in
   height/width/length order, bottom-center location in rectified camera coordinates,
   and camera rotation_y. `training/calib` provides the matching LiDAR-to-camera and
   projection matrices. `training/image_2` contains timestamp-matched camera images.
   The exporter uses recorded calibration rather than inventing KITTI matrices.
5. A KITTI dataset loader converts the camera labels back to LiDAR boxes, typically
   [center_x, center_y, center_z, length, width, height, yaw]. Its dataset preprocessing
   creates info files and any ground-truth sampling database. PointPillars then
   encodes points into pillars and learns classification and box regression targets.

## Four custom classes need custom settings

Use exact names **Pedestrian**, **Car**, **Bikes**, **Trees** consistently in the
loader class list, model heads, anchor settings (for anchor-based PointPillars),
augmentation/database-sampling configuration and evaluation code. Stock KITTI
settings commonly expect Car/Pedestrian/Cyclist and may filter unfamiliar labels.
Renaming Trees to an unrelated KITTI class is not a meaningful evaluation solution.
Use an evaluator that supports all four custom classes, or explicitly report metrics
only for supported classes. KITTI-style files do not imply official KITTI metrics.

Define Bikes consistently before annotation: decide whether it includes bicycles,
motorcycles and riders, and use the same box policy throughout. Trees vary widely in
size; consistent trunk-versus-whole-tree annotation matters for both anchors and
metrics. Estimate dimensions/anchor sizes from reviewed training data rather than
copying car anchors. Do not assume clustered surfaces already bound entire trees.

Configure point-cloud range, voxel size, intensity scaling and sensor axes for this
sensor. Review LiDAR/camera overlays and reconstructed LiDAR boxes on several frames,
including distant pedestrians and vehicles. Unknown occlusion is exported as unknown;
objects outside the camera retain 3D labels but may need loader-specific handling.

Split by recording/session to avoid adjacent-frame leakage. The exporter creates
ImageSets with a default train split; it does not create an independent validation
set for you. Exports from separate recordings reuse local frame IDs: use separate
dataset roots or globally rename every associated file and split entry before merging.

Before full training: generate your framework's dataset info files; inspect loaded
class counts; visualize reconstructed boxes; run one training batch and a validation
batch. Those framework integration checks are still required on your training host.

References:
- https://github.com/open-mmlab/OpenPCDet/blob/master/docs/CUSTOM_DATASET_TUTORIAL.md
- https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/datasets/kitti/kitti_dataset.py
