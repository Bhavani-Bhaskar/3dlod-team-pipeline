# PointPillars prototype training

This module trains a compact **Pedestrian-only** PointPillars-style LiDAR detector from the current
master `outputs/team/kitti` tree. It implements the defining PointPillars flow:
learned per-point pillar features, max pooling into a bird's-eye-view
pseudo-image, a 2D convolutional backbone, and classification/box-regression
heads. The dense head is anchor-free to keep this first prototype small.

Only frames with a `ready` marker and a complete review are included. Accepted
Pedestrian boxes are training labels. Accepted Car, Bikes and Trees boxes are
ignored; rejected, deleted, pending and non-materialized
frames are excluded. Every run rescans the output folder and writes an immutable
dataset fingerprint to its report. Continuing annotation therefore affects the
next run, never a run already in progress.

MCAP 0 is the carefully reviewed recording. Its first contiguous 80% joins the
training split and its final contiguous 20% is held out for validation. All
other ready recordings join training. The reported validation metric therefore
measures Pedestrian detection on the best-reviewed recording without evaluating
the same frames used for optimization.

## Laptop support

The Ryzen 7 7730U laptop has 16 logical CPU threads and about 15 GB RAM, but no
NVIDIA CUDA GPU. It supports small CPU smoke runs. Full-data training should use
the college RTX 5090. Checkpoints are ordinary PyTorch files and can be copied
between the two computers.

Install the CPU build on the laptop:

```bash
.venv/bin/python -m pip install -r requirements-train.txt
```

On the RTX 5090 computer, create a fresh virtual environment and install the
CUDA build shown by the official PyTorch installer for that computer's driver;
do not use the CPU-only index in `requirements-train.txt`. The training code
selects CUDA automatically when a CUDA-enabled PyTorch build is available.

Start the existing server and sign in as administrator:

```bash
.venv/bin/python -m auto_labeling team Data --cache outputs/team --port 8767
```

Open the **Training panel** from the recordings page. Start with 1 epoch, batch
size 1 and 64–256 frames. Use `0` maximum frames only on the RTX 5090 or after a
small run succeeds.

Training reports are written to `reports/training/<run-id>` and checkpoints to
`outputs/training/<run-id>`. A report contains the dataset audit, hardware,
per-epoch history, JSON metrics, CSV metrics, status, and a Markdown summary for
later PDF generation.

The displayed metric is Pedestrian-only approximate axis-aligned BEV AP at IoU 0.25 and 0.50.
It is useful for comparing prototype runs on this dataset, but it is not the
official KITTI rotated 3D AP. All non-pedestrian labels are outside this model.
