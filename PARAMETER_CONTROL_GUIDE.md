# 3DLOD Parameter Control: Learning Guide

This guide explains the parameters used by the **Parameter Control** page and the geometry pipeline that produces the previewed ground points, non-ground clusters, and proposal boxes.

The goal is not to find one magical value. The goal is to understand which stage a parameter controls, what visual evidence to look for, and how to change one value at a time without accidentally hiding the cause of a change.

## 1. The processing story

For one LiDAR frame, the preview follows this order:

```text
raw PointCloud2
    ↓
finite-point and radial-range filtering
    ↓
sensor-to-processing transform
    ↓
ROI crop and ego-vehicle removal
    ↓
voxelization
    ↓
constrained RANSAC ground-plane fitting
    ↓
ground / non-ground split
    ↓
adaptive DBSCAN clustering of non-ground voxels
    ↓
oriented box fitting and dimension filtering
    ↓
optional pedestrian ground-completion suggestion
```

The map makes these stages visible:

- Brown points: points classified as ground.
- Blue points: retained non-ground points before cluster coloring.
- Colored points: non-ground voxel representatives assigned to DBSCAN clusters.
- Cyan or colored lines: neighbor connections used by the DBSCAN expansion graph.
- Green wireframes: generated proposal boxes.
- Translucent range shell: the radial minimum and maximum range.
- Translucent ROI and ego boxes: the coordinate limits applied before clustering.
- Ground threshold band: the fitted plane and its threshold neighborhood.

The preview is temporary. It runs the real proposal pipeline in memory for the selected MCAP frame. It does not overwrite prepared frames, saved annotations, or the original MCAP.

## 2. Defaults and recording-specific values

The page now shows **Saved baseline** beside every control. This is the value stored in the selected recording's preparation manifest. It is the value that was used to prepare that recording.

The global configuration in `configs/default.json` currently uses these baseline values:

| Parameter | Default |
|---|---:|
| Minimum range | `0.5 m` |
| Maximum range | `90 m` |
| Voxel size | `0.12 m` |
| ROI minimum | `[-60, -40, -5]` |
| ROI maximum | `[80, 40, 6]` |
| Ground threshold | `0.18 m` |
| RANSAC iterations | `180` |
| Maximum ground tilt | `20°` |
| Ground seed maximum Z | `-0.5 m` |
| Minimum ground inliers | `100` |
| DBSCAN base neighborhood | `0.55 m` |
| DBSCAN range scale | `0.008` |
| DBSCAN maximum neighborhood | `1.0 m` |
| DBSCAN minimum samples | `5` voxels |
| Minimum cluster points | `12` points |
| Minimum box dimensions | `[0.15, 0.1, 0.2] m` |
| Maximum box dimensions | `[18, 6, 5] m` |
| Ground completion | enabled |
| Ground clearance | `0.03 m` |
| Maximum extension | `1.2 m` |
| Maximum completed height | `2.7 m` |
| Minimum local ground points | `5` points |
| Default generated class | `Pedestrian` |

Some recordings intentionally override global values. For example, `configs/recording_0.json` uses an ego mask of `[-3.8, -1, -2.1]` to `[0.7, 1, 0.5]` and a lower ground seed limit of `-1.0 m`. Therefore, always trust the **Saved baseline** shown after selecting the recording.

The **Reset values** button restores the saved baseline for the selected recording. A changed field is outlined in yellow and shows `modified`. This makes it clear which values differ from the previous preparation run.

## 3. Input filtering and coordinate region

### Minimum range (m)

**Default:** `0.5 m`

**Allowed:** `0–100 m`

This removes points whose radial distance from the sensor is smaller than the value. It is useful for removing the sensor body, mounting structure, or very-near returns that are not part of the scene.

The radial distance is computed before the processing transform, so this is a sensor-space filter. Increasing it creates a larger empty area around the sensor and may remove nearby feet or objects. Decreasing it retains more near-sensor points but may also retain vehicle or sensor artifacts.

**Example:** Changing `0.5` to `2.0` removes everything within a 2 m radius. On the map, the inner translucent range boundary grows and nearby points disappear. If a pedestrian standing close to the sensor loses points, the value is too large.

### Maximum range (m)

**Default:** `90 m`

**Allowed:** `0.1–300 m`, and greater than minimum range

This removes distant points before voxelization and clustering. It controls how much of the scene can participate in later stages.

Increasing it includes more distant returns, but distant LiDAR is usually sparse. The extra points can add noise or create weak clusters. Decreasing it creates a smaller outer translucent range boundary and makes the preview concentrate on nearby objects.

**Example:** Change `90` to `30`. The outer shell contracts to 30 m, distant points vanish, and the DBSCAN link count may decrease. This is useful when the annotation task only concerns a near-field area.

### Voxel size (m)

**Default:** `0.12 m`

**Allowed:** `0.01–2 m`

Voxelization groups points into 3D grid cells and replaces each occupied cell with its point-centre representative. It reduces computation and makes clustering less sensitive to tiny sampling differences.

Smaller voxels preserve detail and separate nearby objects better, but produce more points and slower previews. Larger voxels are faster, but thin objects can merge, small pedestrians can lose shape, and box edges become less precise.

**Example:** At `0.12 m`, a pedestrian may have a useful vertical column of representatives. At `0.5 m`, several body parts may collapse into a few representatives and two nearby pedestrians may appear connected.

### Sensor → processing transform

**Default:** identity matrix

```text
[[1, 0, 0, 0],
 [0, 1, 0, 0],
 [0, 0, 1, 0],
 [0, 0, 0, 1]]
```

This 4×4 rigid transform rotates and translates sensor coordinates into the processing coordinate frame. ROI limits, the ego mask, ground fitting, and generated boxes all operate in the processing frame.

The last row must remain `[0, 0, 0, 1]`. A wrong transform can make a level road appear tilted, move the ego mask away from the vehicle, or place boxes in unexpected locations.

**Example:** A 90° yaw rotation swaps the directions in which the scene is displayed. A translation moves the sensor origin relative to the processing frame. Do not change this experimentally unless you know the calibration convention.

### ROI minimum and ROI maximum `[x, y, z]`

**Defaults:**

```text
ROI minimum = [-60, -40, -5]
ROI maximum = [80, 40, 6]
```

**Allowed:** three values from `-1000` to `1000 m`; maximum must be greater than minimum on every axis.

The region of interest is an axis-aligned processing-space box. Points outside it are removed before voxelization and ground fitting.

ROI is often more useful than changing maximum radial range because it can limit directions independently. For example, it can keep a long forward area while reducing the left and right sides.

**Example:** Change ROI maximum X from `80` to `30`. The translucent ROI box becomes shorter in the forward direction and objects beyond 30 m on that axis disappear.

## 4. Ego-vehicle mask

### Ego minimum and ego maximum `[x, y, z]` or `null`

**Default:** `null` / `null` in the global configuration. Some recordings have an active mask.

These two corners define a box around the sensor platform or vehicle body. Points inside it are removed after the transform and ROI crop. Both corners must be present together, or both must be `null`.

**Example:**

```text
ego_min = [-3.8, -1.0, -2.1]
ego_max = [0.7, 1.0, 0.5]
```

This removes returns from the vehicle body in that processing-space region. If the ego box is too small, vehicle points remain and may become false clusters. If it is too large, nearby scene objects may be removed.

Turn the **ROI / ego regions** layer on to see the mask in the preview. Use `null` only when the point cloud has already removed the ego vehicle or the sensor is not mounted on a structure that needs masking.

## 5. Ground plane · constrained RANSAC

Ground removal estimates a plane from lower points and then marks points close to that plane as ground. The implementation uses deterministic random sampling with a fixed seed, so the same input and parameters produce repeatable results.

### Plane distance threshold (m)

**Default:** `0.18 m`
**Allowed:** `-100–100 m`; practical values are usually `0.02–0.30 m`

After a candidate plane is proposed, a voxel counts as ground when its distance to the plane is less than this threshold.

Increasing the threshold removes a thicker band. It can remove road points robustly on noisy data, but may also remove feet, curbs, or low object points. Decreasing it preserves more low points but may leave a visible ground layer in the non-ground cloud.

**Map experiment:** Enable **Ground threshold band**, then change `0.18` to `0.05` and `0.30`. The band becomes thinner or thicker. Watch whether the brown ground layer expands into object feet.

### RANSAC iterations

**Default:** `180`
**Allowed:** `1–2000`

Each iteration samples three lower points, constructs a plane candidate, checks its tilt, and counts supporting points. More iterations increase the chance of finding a strong plane in noisy data, but increase preview time.

Low values are fast but can occasionally select a poor plane. High values are more robust when the lower cloud contains outliers, but do not fix a fundamentally wrong seed limit or coordinate transform.

**Example:** If the road is visible but the preview sometimes fits a slanted object surface, increase iterations from `180` to `500` and compare the fitted plane. If the result does not improve, inspect `seed_max_z` and `max_tilt_degrees` instead.

### Maximum tilt (degrees)

**Default:** `20°`
**Allowed:** `0–89°`

This rejects candidate planes whose normal is too far from vertical, meaning the plane is too steep relative to horizontal ground.

Lower values enforce a flatter ground assumption. Higher values allow ramps, hills, or tilted sensor frames, but can permit walls or vehicle surfaces to compete as ground.

**Example:** For a level indoor floor, `10–20°` is usually a reasonable constraint. For a steep ramp, a larger value may be necessary, but confirm that the selected plane still follows the floor rather than a wall.

### Seed points at or below Z (m)

**Default:** `-0.5 m` globally; some recordings use `-1.0 m`

Only points at or below this processing-space Z value are allowed to seed RANSAC. This prevents elevated objects from defining the ground plane.

If the value is too low, there may be too few seeds and ground removal can be disabled. If it is too high, lower parts of objects may enter the seed set.

**Example:** If the road is around `Z=-1.2 m`, a seed limit of `-0.5 m` includes the road. If the sensor transform places the road near `Z=0`, the old limit may exclude it and should be reconsidered together with the transform.

### Minimum ground inliers

**Default:** `100`
**Allowed:** `3–1,000,000` voxels

The best candidate plane must have at least this many supporting voxels. If it does not, the pipeline refuses to claim that a reliable ground plane was found and ground removal is disabled for that frame.

Increasing this protects against accidental planes in sparse scenes, but may disable ground removal for small or distant frames. Decreasing it allows ground removal with less support, but makes false plane detection more likely.

## 6. Non-ground clustering · adaptive DBSCAN

DBSCAN groups non-ground voxel representatives. A point has an adaptive neighborhood radius:

```text
effective_radius(point) = min(
    maximum_neighborhood,
    base_neighborhood + range_scale × horizontal_distance_from_sensor
)
```

Two voxels are connected only when their separation is accepted by both points' radii. The map's neighbor links come from this same graph. They are not decorative lines.

### Base neighborhood (m)

**Default:** `0.55 m`
**Allowed:** `0.001–10 m`

This is the starting connection radius for nearby non-ground voxels.

Increasing it joins more nearby points and can merge separate objects. Decreasing it separates objects more aggressively, but can break a single sparse object into several fragments.

**Map experiment:** Enable **DBSCAN neighbor links** and lower `0.55` to `0.25`. Links disappear, clusters fragment, and generated boxes may decrease or disappear. Raise it to `0.9` and look for neighboring pedestrians or objects becoming connected.

### Range scale

**Default:** `0.008`
**Allowed:** `0–1`

LiDAR point density usually decreases with distance. This value allows the connection radius to grow with horizontal distance from the sensor.

At `0`, every point uses the base radius, so distant sparse objects may fragment. Increasing it gives distant points more tolerance. Too much scaling can merge far-away objects or create large links.

**Example:** If nearby clusters look good but distant pedestrians are fragmented, increase `0.008` slightly. If distant clusters merge into large blobs, reduce it or lower `max_eps`.

### Maximum neighborhood (m)

**Default:** `1.0 m`
**Allowed:** `0.001–20 m`, and at least the base neighborhood

This caps the adaptive radius. It prevents the range-scale term from creating unreasonably large connections.

If the cap is too small, distant clusters remain fragmented even when range scaling is enabled. If it is too large, distant objects can connect across empty space.

### Minimum samples

**Default:** `5` voxels
**Allowed:** `1–1000` voxels

This is the local density requirement for DBSCAN core behavior. A voxel needs at least this many accepted neighbors to start or expand a cluster.

Increasing it removes sparse noise and makes clusters more conservative. Decreasing it allows small sparse groups to form clusters, but also admits isolated noise.

**Example:** If a pedestrian has only a few retained voxels and never forms a cluster, lowering `5` to `3` may help. Check that random points do not become boxes at the same time.

### Minimum cluster points

**Default:** `12` points
**Allowed:** `1–1,000,000` points

After DBSCAN forms a group, this threshold decides whether that group is large enough for box generation. It is separate from `min_samples`: `min_samples` controls local connectivity, while `min_points` controls final cluster acceptance.

Increasing it suppresses small clusters and reduces proposal count. Decreasing it creates proposals from smaller objects, but can produce unstable boxes from noise.

### How to read DBSCAN links and colors

Turn on **DBSCAN clusters** and **DBSCAN neighbor links**. A good object cluster should look like a connected local group with links mostly inside its own shape. A link crossing a visible gap may indicate an overly large radius. Many isolated colors or tiny fragments may indicate a radius that is too small, too few points, or excessive ground removal.

The implementation labels noise as `-1`; noise is not used to generate a proposal box. Hovering a voxel reports its cluster number, noise status, and effective radius.

## 7. Proposal box dimensions and class

### Minimum box dimensions `[length, width, height]`

**Default:** `[0.15, 0.1, 0.2] m`
**Allowed:** three values from `0–100 m`, each below its corresponding maximum

Fitted clusters smaller than any minimum dimension are rejected. This is a geometric sanity filter, not a semantic classifier.

Increasing a minimum removes tiny or partial proposals. Decreasing it allows small objects through, but can turn isolated noise into boxes.

### Maximum box dimensions `[length, width, height]`

**Default:** `[18, 6, 5] m`
**Allowed:** three values from `0–100 m`, each above its corresponding minimum

Fitted clusters larger than any maximum dimension are rejected. This prevents a merged cluster, wall, or large ground artifact from becoming one giant box.

**Example:** If two pedestrians are incorrectly joined into one wide box, reducing the maximum width can suppress that proposal, but it does not fix the DBSCAN merge. First inspect the links and reduce the neighborhood radius if appropriate.

### Default generated class

**Default:** `Pedestrian`

This is the initial label assigned to a new geometry proposal. It is not a learned semantic prediction. Human review can change the class in the frame viewer.

## 8. Pedestrian ground completion

Ground completion can create a reversible suggestion to extend a supported pedestrian proposal downward toward the estimated ground plane. It does not silently overwrite human-reviewed geometry.

### Enable ground completion

**Default:** enabled

When enabled, a supported pedestrian-shaped proposal can receive a `ground_completion` suggestion. The suggestion becomes available only when the cluster dimensions, plane, and local support satisfy the safety checks in the pipeline.

Disable it to see boxes without this automatic downward completion behavior.

### Ground clearance (m)

**Default:** `0.03 m`
**Allowed:** `0–10 m`

The completed bottom is kept this distance above the estimated ground. A small positive clearance avoids placing the box below or exactly inside the fitted road plane.

Increasing it lifts the completed bottom farther from the ground. Decreasing it makes the box reach closer to the plane.

### Maximum extension (m)

**Default:** `1.2 m`
**Allowed:** `0–10 m`

This caps how far downward a partial pedestrian proposal may be extended. It prevents a bad ground estimate from creating a very long artificial box.

### Maximum completed height (m)

**Default:** `2.7 m`
**Allowed:** `0.1–20 m`

Even when the bottom can be extended, the completed total height must remain below this value. Lowering it makes completion more conservative for tall or uncertain objects.

### Minimum local ground points

**Default:** `5` points
**Allowed:** `0–1,000,000` points

The pipeline requires this many nearby ground points before trusting local ground support for completion. Increasing it avoids completion in areas with weak ground evidence, but may disable completion in sparse scenes.

## 9. A safe learning workflow

Use one frame and change one parameter at a time:

1. Open **Parameter Control** and note the **Saved baseline** values.
2. Start with the **Range shell**, **ROI / ego regions**, and **Ground threshold band** layers.
3. Change maximum range and observe which points disappear before clustering.
4. Reset values, then change voxel size and observe point density.
5. Enable DBSCAN clusters and neighbor links.
6. Change `eps`, `range_scale`, and `min_samples` one at a time. Watch links, colors, and proposal boxes together.
7. Change dimension limits only after the clusters look reasonable.
8. Use ground completion parameters last, because completion depends on both the fitted plane and the proposal shape.
9. Use **Reset values** whenever you want to compare against the previous preparation baseline.

## 10. Common symptoms and likely causes

| What you see | First parameters to inspect |
|---|---|
| Near-sensor ring or vehicle points remain | Minimum range, ego mask, sensor transform |
| Distant points clutter the map | Maximum range, ROI maximum, voxel size |
| Road remains as non-ground points | Ground threshold, seed maximum Z, RANSAC iterations |
| Objects lose their feet | Ground threshold is too large, or ground plane is too high |
| One object breaks into many clusters | Base neighborhood, range scale, maximum neighborhood, voxel size |
| Two nearby objects merge | Base neighborhood, maximum neighborhood, range scale, voxel size |
| Many tiny proposal boxes appear | Minimum samples, minimum cluster points, minimum box dimensions |
| Large wall or merged blob becomes a box | Maximum box dimensions, DBSCAN neighborhood, ROI |
| No ground is removed | Minimum ground inliers, seed maximum Z, transform, available lower points |
| Preview becomes slow | Voxel size, maximum range, RANSAC iterations, excessive DBSCAN radius |

The most important rule is: **fix the earliest incorrect stage first**. If the range or ROI is wrong, changing DBSCAN cannot recover the removed points. If DBSCAN connects the wrong points, changing box dimensions only hides the symptom rather than fixing the cluster.
