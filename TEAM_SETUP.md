# Updated Desktop workflow

Your existing data and account database are in `outputs/team`. Restart using that cache;
do not switch to `team_v2` unless you want an empty separate project.

```bash
cd /home/bhaskar/Desktop/3dlod_team_pipeline/3dlod_pipeline
python -m auto_labeling team /home/bhaskar/robot_ws/src/3DLOD/Data --cache outputs/team --port 8767
```

Use the Python environment where you installed requirements (for example `.venv/bin/python`
instead of `python`). Stop the older server first, restart, then refresh browser tabs.

## Owner and reviewers

Startup prints a private, one-time administrator setup link if no administrator exists.
Open that link on your computer, choose your own username and password, then sign in.
You can use your existing username to make it the owner account. The setup link must
not be shared. Open **Admin page** to create reviewer accounts, reset passwords,
re-enable/disable users or release abandoned frame locks. The page and every admin
API require an administrator session; reviewers get HTTP 403. Anonymous users must
sign in to read recordings, clouds, images or reviews. Passwords are hashed and cannot
be displayed; resets replace them and revoke existing sessions.

## One save action

Review all objects, adjust labels/boxes and delete unwanted boxes. Click **Save reviewed
frame** (or Ctrl+S). Remaining pending boxes become accepted, the frame is marked reviewed,
and the host writes:

- `outputs/team/records/<recording-id>/reviews/<frame>.json`: full human-readable review.
- `outputs/team/kitti/<recording-id>/training/velodyne/<frame>.bin`: float32 XYZI.
- `outputs/team/kitti/<recording-id>/training/label_2/<frame>.txt`: accepted KITTI labels.
- Matching `training/calib` and `training/image_2` files, plus `ImageSets/train.txt`.

The app displays the destination only after these writes succeed. If calibration/image
assets are unavailable, the review is still saved and an export error is shown. Correct
the issue and click Save again. There is no separate export command for this workflow.
Simply opening a frame does not certify its proposals or save it as training ground truth.
Navigation warns before discarding unsaved edits. Existing drafts are preserved as drafts.

Keep separate recording dataset roots: frame IDs are local to each recording. Stop
reviewing before copying or training from this dataset. Read POINTPILLARS.md: four custom
classes require compatible loader/model/anchor/evaluation settings and a train/val split.
These are KITTI-style files, not a promise that stock PointPillars config trains unchanged.

## Automatic pedestrian height completion

Untouched pedestrian candidates with plausible size and nearby ground support automatically
extend their lower face to 3 cm above the estimated ground, preserving the observed top.
The maximum extension is 1.2 m and completed height is limited to 2.7 m. No ground support
means no automatic extension. The earlier observed fit is retained and can be restored.
Existing manually corrected or accepted reviews are preserved. Untouched pending draft
boxes may receive the extension when reopened. Relabeling an automatically extended box
to Trees, Car or Bikes restores its observed fit; tree clustering itself is unchanged.

Empty space inside a correct box is normal for sparse LiDAR, but wrong box extents still
alter regression targets and overlap/anchor assignments. Check the actual full figure and
local ground; this cannot reconstruct hidden feet or infer a missing head reliably.

## Remote team access

After creating your administrator and reviewers, keep the app running and run:

```bash
cloudflared tunnel --url http://127.0.0.1:8767
```

Share the generated HTTPS URL with reviewers, plus their individual credentials privately.
Keep the host running. The temporary hostname changes after restarting the tunnel.
Never share the private administrator setup link. No MCAP proposals are preloaded;
only the selected recording is indexed and selected frames are prepared. The filtered
copy remains excluded. Separate users can edit different frames of the same recording;
frame locks and version checks prevent conflicting saves.
