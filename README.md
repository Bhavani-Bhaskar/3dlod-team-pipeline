# 3DLOD LiDAR Annotation Studio

3DLOD is a local web app for preparing LiDAR recordings, reviewing 3D object
annotations, curating tree candidates, and exporting training data. Its current
default classes are **Pedestrian** and **Trees**. It works with ROS 2 MCAP files
and keeps the large recordings and review database on the host computer.

## Start the website

### Requirements

- Linux with Python 3.10 or newer
- The project virtual environment and packages from `requirements.txt`
- One or more ROS 2 `.mcap` recordings in a dataset folder

From the project directory:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m auto_labeling team Data --cache outputs/team --port 8767
```

Open <http://127.0.0.1:8767>. Keep the terminal running while using the site.
The first start prints a private administrator setup link. Open it on the host,
create the administrator account, and use the Admin page to create team member
accounts. Passwords are stored as hashes; the app does not display them.

`Data` is the default dataset folder. You can use another folder and cache:

```bash
python -m auto_labeling team /path/to/my_dataset \
  --cache outputs/my_dataset_run --port 8767
```

Each dataset folder should contain the original MCAP files directly. The app
discovers them and shows their original filenames in Workspace.

## The workflow

The website’s main stages are:

1. **Workspace** — choose a dataset folder.
2. **Configure** — select the LiDAR PointCloud2 topic and, optionally, a camera
   image topic.
3. **Prepare** — extract and prepare the selected sensor data. Preparation status
   is shown for each recording.
4. **Annotate** — open a recording and review its 3D frames. Draw, edit, accept,
   reject, or remove oriented boxes. Pedestrian and Trees can be labelled in the
   same frame. Camera controls appear when synchronized images were prepared.
5. **Review** — inspect incomplete frames, propagated boxes, and tree proposals.
   A box carried into the next frame remains a suggestion until reviewed.
6. **Augment** — inspect tree exemplars and create a sensor-aware augmented copy
   for training frames after a reviewed export exists.
7. **Validate / Export** — review class counts and recording-based splits, then
   create a versioned LiDAR training package from completed reviews.

Admin and team progress pages are available from the workspace. Admins can
create members, reset credentials, remove members, and check progress.

## Choosing or changing ROS topics

Topic selection is saved per dataset. If a dataset already has prepared frames,
the app prevents changing its topics in place because that could disconnect
existing annotations from their source frames. To try different topics, create a
new dataset folder containing copies of the original `.mcap` files, then start
the app with a new cache path. Do not copy prepared `outputs` into the new cache.

The camera topic is optional. LiDAR-only preparation and native 3D export remain
available; camera overlays and camera-based KITTI assets require valid
synchronized images and calibration.

## Tree analysis

- **Tree structure** visualizes the bottom-up point graph and its pruned
  subtrees. It is an experimental structure tool, separate from ordinary box
  proposals.
- **Tree candidate gallery** lets you choose an MCAP and frame, inspect cluster
  points and boxes, and export selected candidate rows to CSV. A candidate that
  passes automatic filters is still a proposal, not a reviewed annotation.
- **Tree exemplar audit** is for individually approving tree boxes for later
  copy-paste augmentation. A gallery CSV selection does not approve exemplars.
- The gallery’s **Automatically accept non-pedestrian-shaped tree matches**
  option is an explicit filter exception. It can accept a candidate that overlaps
  a saved pedestrian reference only when its dimensions fall outside the
  pedestrian size envelope and its remaining geometry checks pass. The separate
  exception ground limit is shown beside the option. Review the resulting boxes
  before using them as training labels.

Ground removal, DBSCAN, box fitting, and their visualization controls are
available from the frame viewer’s Parameter Control view. See
[PARAMETER_CONTROL_GUIDE.md](PARAMETER_CONTROL_GUIDE.md) for definitions,
examples, and effects on the point cloud.

## Where files are stored

All local data is outside the source package:

```text
Data/                                  original MCAP recordings
outputs/team/                          accounts, reviews, prepared frames,
                                       exports, and gallery job results
backups/preprocessing-reset-.../       preserved preprocessing/review snapshot
```

The cache path passed with `--cache` identifies the active app data. Keep it
stable when reopening an existing project. Back up the cache before major
experiments. The preprocessing reset snapshot remains in place because the app
uses its pedestrian references when matching tree candidates to old reviewed
frames.

The `.venv` is machine-specific and should be recreated on another computer.
Never commit MCAPs, prepared frames, SQLite databases, credentials, or local
environment files.

## Training

Training is performed separately from the website using the project’s GPU
notebook and training code. The website export contains reviewed labels,
LiDAR-native point clouds, provenance, and a split manifest. Use the generated
manifest when preparing the training run. Augmented frames are written as a
separate copy and are limited to the training split.

See [POINTPILLARS.md](POINTPILLARS.md) for export conventions and
[TEAM_SETUP.md](TEAM_SETUP.md) for account and review details.

## Developer checks

Run the test suite with:

```bash
python -m unittest discover -s tests -v
node tests/test_review_ui.cjs
node tests/test_team_ui.cjs
```

Tests do not replace a browser check of 3D controls, dataset preparation, or
visual annotation quality.
