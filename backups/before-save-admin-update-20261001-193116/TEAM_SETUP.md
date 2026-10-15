# On-demand team review — setup and use

Use this workflow instead of `run-all`. The host holds the MCAP files and runs the
app. Reviewers only need browsers; they can be on different networks.

## 1. Install

Extract `3dlod_team_pipeline.zip`, then open its `3dlod_pipeline` folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Accounts are created in the browser; no account commands are necessary.

## 2. Start the app — no batch preprocessing

```bash
.venv/bin/python -m auto_labeling team \
  /home/bhaskar/robot_ws/src/3DLOD/Data \
  --cache outputs/team_v2 \
  --config configs/recording_0.json \
  --port 8767
```

Open the **private administrator setup link printed in the terminal**. Create your
administrator username/password, then sign in. Use **Manage users** on the recordings
page to create reviewers, reset passwords/re-enable accounts, disable accounts, or
release abandoned frame locks. Passwords require 12 characters and are stored as
salted hashes. The private setup key is single-use and must not be shared. Complete
setup before sharing the public tunnel. Subsequent starts use ordinary sign-in at
http://127.0.0.1:8767. Keep the terminal running.

Use the new `outputs/team_v2` cache for this version because class/configuration settings
changed. Keep your old cache as a backup: existing reviewed annotations are not
silently migrated or regenerated. The app refuses to reuse incompatible frame caches.

1. The recordings page lists original MCAPs, reviewed/remaining frame counts, and
   active reviewers. `_10_filtered.mcap` remains excluded without deleting it.
   Counts use MCAP footer statistics, without decoding clouds or creating proposals.
   If a file has no summary, its count becomes available after indexing that file.
2. Open any recording. Only that file's timestamps are indexed. Teammates may open
   the same recording and work on different frames. Select any frame or use Frame #.
3. A frame is locked before loading its proposals. One account holds one frame at a
   time. Switching atomically releases the earlier frame; a failed attempt to enter
   another user's frame keeps your earlier lock. Next unreviewed skips active locks.
4. Inspect the nearest camera image and signed timestamp difference. Matching uses
   sensor timestamps with a 100 ms tolerance, not a fixed 13 Hz frame ratio. Expand
   the camera image as needed. Cuboid overlays require recorded camera calibration.
5. Labels are **Pedestrian** (default), **Car**, **Bikes**, **Trees** only. Defaults
   and geometry suggestions are not confirmed detections. Tick multiple objects,
   choose a label and Apply label, then Accept selected after checking them.
6. Delete box / Delete selected immediately removes unwanted boxes from the scene.
   No Reject step is needed. Deleted objects remain as audit tombstones and never
   become training labels. Undo last edit restores recent edits/deletions in the
   current session (up to 30 actions); it does not undo edits after leaving a frame.
7. Add missing objects and edit box coordinates. Where supported, **Extend pedestrian
   to ground** fills the lower vertical gap. It preserves the observed top/footprint,
   uses nearby ground support, and limits extension to 1.2 m and total height to 2.7 m.
   This is inferred extent, not newly observed points. Restore observed fit reverses
   it. Tree generation and automatic cluster extents remain unchanged.
8. Save drafts; mark fully reviewed only after checking all objects and missed
   objects. Only fully reviewed frames are exported. Keyboard A accepts, R rejects,
   N finds next available unreviewed frame, Ctrl+S saves. Save before switching.
9. Recordings / Sign out releases your current lock. Closing a tab releases it after
   expiry, not immediately. The administrator can release an abandoned lock.

Locks renew each minute and expire after 15 minutes without renewal. Transactions
and revision checks reject conflicting saves. Sessions expire after 24 hours.
Separate teammates need separate accounts. Unsaved edits exist only in their tab.

### Feet and ground removal

The RANSAC ground threshold can include points near the shoes. Clustering can also
split sparse feet from a torso when no connecting leg points exist. Simply reducing
the ground threshold can introduce more road fragments. This version retains all
preprocessed points for display and export, and offers a local-ground completion
suggestion without changing automatic tree boxes. It does not recover missing heads,
hidden feet positions, or correct horizontal extents automatically. Inspect each fit.

## 3. Free public HTTPS access without buying a domain

The easiest **temporary pilot** is Cloudflare Quick Tunnel. It requires no domain
purchase or Cloudflare account. It provides a random HTTPS address; there is still
a web address, but you do not manage or pay for a domain.

Install `cloudflared` for your OS from Cloudflare's official instructions:
https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/

With the app running, open a second terminal:

```bash
cloudflared tunnel --url http://127.0.0.1:8767
```

Copy the generated `https://...trycloudflare.com` URL and share it with your team.
They open that URL and sign in with their individual reviewer accounts. Do not
share the localhost URL: it refers to each user's own computer. No router port
forwarding is required. Keep both terminals and the host computer running.

The generated hostname changes when the tunnel restarts. Quick Tunnels are for
trials/development, not a permanent service with uptime guarantees. Network speed,
server CPU and the host's uptime still limit performance. The app is not publicly
published merely by starting `team`; the tunnel is the sharing step. This package
has not started a public tunnel or sent your recordings to any external service.
The HTTPS tunnel carries the frames/images your reviewers request; the MCAP files
remain on your host.

Reference: https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/

For longer-term use, keep the same app/cache on an always-on host and place it
behind a stable HTTPS reverse proxy or access-controlled network. A VPS usually
has a recurring cost. Tailscale private sharing is another option if everyone is
willing to install a client; it avoids a public URL but has its own plan limits.
The free Quick Tunnel is the simplest choice to try this team workflow now.

## Better person evidence: optional local image detector

Clustering finds connected surfaces; it cannot reliably distinguish people from
trunks, poles or bushes. Size/ground-distance checks can flag implausible proposals,
but suppressing all stationary objects would also remove people standing still.
The default team mode therefore ranks proposals by geometry and displays the camera
image for human validation. It does not claim to be a trained pedestrian detector.

To add pretrained camera person/vehicle evidence, install CPU PyTorch/Torchvision
using their official package source (or use the appropriate GPU install from
https://pytorch.org/get-started/locally/):

```bash
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

.venv/bin/python -m auto_labeling team \
  /home/bhaskar/robot_ws/src/3DLOD/Data \
  --cache outputs/team_v2_vision \
  --config configs/recording_0.json \
  --port 8767 --vision
```

Use the private setup link printed for that new cache, then create accounts in Manage users.
Use a separate cache when changing inference settings so you don't mix reviewed
annotations with different proposal versions. Existing reviews are never silently
regenerated. GPU selection is not exposed in this implementation; the optional
SSDLite model runs on CPU by default.

The optional model is Torchvision SSDLite320 MobileNetV3 with COCO pretrained weights
(about 13 MB for weights, separate from the larger PyTorch installation). First use
downloads weights into the cache's `models` folder. Inference runs locally. Person,
car, truck, bus, motorcycle and bicycle image detections above 0.5 confidence are
matched to projected 3D boxes by image overlap. Matched classes appear as suggestions;
the user's chosen class is not overwritten. Purple rectangles show camera detections.
Unmatched clusters are marked uncertain, not deleted. Out-of-view clusters remain
reviewable without camera evidence. Overlap can be ambiguous when objects occlude
one another; humans still validate the result. Missed 3D clusters are not automatically
created from 2D detections in this version.

Model reference:
https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html

Detector integration and matching logic are implemented. Matching logic is unit
tested; actual pretrained-model inference was not run in the authoring environment
because Torch/Torchvision were not installed. Detection accuracy on your recordings
is not measured yet. Evaluate a reviewed sample containing pedestrians, vehicles,
trees and structures before treating image evidence as useful at your chosen threshold.

## Export a reviewed recording as KITTI-style data

The recording ID is displayed on its selection card and is the 16-character directory name under `outputs/team_v2/records/`.
Each such directory has `manifest.json` with its source MCAP path. Use the ID for
that recording:

```bash
.venv/bin/python -m auto_labeling team-export \
  --cache outputs/team_v2 \
  --record YOUR_RECORDING_ID \
  --destination outputs/kitti_recording_0
```

This takes a consistent snapshot of saved reviews from SQLite and exports accepted
objects from fully reviewed frames. Other unvisited/unreviewed frames are not
processed for export. Keep the MCAP files available for KITTI camera/calibration
export. See POINTPILLARS.md for coordinate conventions and the required training configuration. Don't use the legacy `export-kitti` directly on a team cache:
SQLite, not per-frame review JSON files, is the authority in team mode.

## Storage, performance and checks

- Cache layout: `records/<id>/index.json`, `manifest.json`, `points/`, `proposals/`,
  `images/`. Only visited frames get point/proposal/image files.
- `team.sqlite3` stores accounts, sessions, claims, current reviews and review history.
- Use one app process/Uvicorn worker per cache, on local storage. Two background
  workers process different files; frames within one file are serialized to protect
  caches. This targets a small team on a single host, not a distributed deployment.
- Back up the cache and MCAPs. Stop the server before copying the entire cache, or
  use SQLite's backup API for a consistent live database backup. Do not copy only
  the database file while ignoring its active WAL. Local cache storage is not cloud
  backup. A stopped host is inaccessible to the team.
- The new mode does not import old review JSON automatically. Keep previous outputs
  separately. Random-access proposals do not get temporal track IDs, since the app
  does not precompute surrounding frames; the offline batch path still has tracking.
- Authentication/lease/save tests and API integration tests passed. The JavaScript
  tests use a mocked DOM; visual browser QA and external tunnel access remain to be
  checked on the running host. This is a functional small-team pilot, not a claim of
  a completed production security assessment.

Run tests after installing `requirements-dev.txt`:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
node tests/test_review_ui.cjs
node tests/test_team_ui.cjs
```
