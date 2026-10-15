"""Deterministic geometry proposals; no pretrained model or semantic inference."""
from collections import deque
import numpy as np
from scipy.spatial import cKDTree


def preprocess(points, cfg):
    p = points[np.isfinite(points[:, :3]).all(axis=1)].copy()
    r = np.linalg.norm(p[:, :3], axis=1)
    p = p[(r >= cfg['min_range']) & (r <= cfg['max_range'])]
    t = np.asarray(cfg['sensor_to_processing'])
    p[:, :3] = p[:, :3] @ t[:3, :3].T + t[:3, 3]
    p = p[np.all((p[:, :3] >= cfg['roi_min']) & (p[:, :3] <= cfg['roi_max']), axis=1)]
    if cfg['ego_min'] is not None:
        ego = np.all((p[:, :3] >= cfg['ego_min']) & (p[:, :3] <= cfg['ego_max']), axis=1)
        p = p[~ego]
    return p


def voxelize(xyz, size):
    if not len(xyz):
        return xyz.copy(), np.empty(0, dtype=int)
    _, inverse = np.unique(np.floor(xyz / size).astype(np.int64), axis=0, return_inverse=True)
    count = np.bincount(inverse)
    means = np.column_stack([np.bincount(inverse, weights=xyz[:, d]) / count for d in range(3)])
    return means, inverse


def ground_mask(xyz, cfg):
    """Constrain RANSAC to near-horizontal planes in the lower cloud."""
    seeds = xyz[xyz[:, 2] <= cfg['seed_max_z']]
    if len(seeds) < max(3, cfg['min_inliers']):
        return np.zeros(len(xyz), dtype=bool), None
    rng = np.random.default_rng(17)
    sample = seeds if len(seeds) <= 12000 else seeds[rng.choice(len(seeds), 12000, replace=False)]
    best, plane = 0, None
    for _ in range(cfg['iterations']):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if abs(normal[2]) < np.cos(np.deg2rad(cfg['max_tilt_degrees'])):
            continue
        offset = -normal @ a
        score = np.count_nonzero(np.abs(sample @ normal + offset) < cfg['threshold'])
        if score > best:
            best, plane = score, (normal, offset)
    if plane is None or best < cfg['min_inliers']:
        return np.zeros(len(xyz), dtype=bool), None
    normal, offset = plane
    mask = np.abs(xyz @ normal + offset) < cfg['threshold']
    return mask, [*normal.tolist(), float(offset)]


def cluster(xyz, cfg):
    """DBSCAN with symmetric distance-adaptive neighborhoods, bounded memory."""
    n = len(xyz)
    labels = np.full(n, -1, dtype=int)
    if not n:
        return labels
    tree = cKDTree(xyz)
    radii = np.minimum(cfg['max_eps'], cfg['eps'] + cfg['range_scale'] * np.linalg.norm(xyz[:, :2], axis=1))
    visited = np.zeros(n, dtype=bool)

    def neighbors(i):
        ids = np.asarray(tree.query_ball_point(xyz[i], radii[i]), dtype=int)
        # Require both points to accept the edge, avoiding order-dependent asymmetric reachability.
        return ids[np.linalg.norm(xyz[ids] - xyz[i], axis=1) <= np.minimum(radii[i], radii[ids]) + 1e-10]

    label = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nearby = neighbors(i)
        if len(nearby) < cfg['min_samples']:
            continue
        labels[i] = label
        queue = deque([i])
        while queue:
            j = queue.popleft()
            near = neighbors(j)
            if len(near) < cfg['min_samples']:
                continue
            for k in near:
                if labels[k] == -1:
                    labels[k] = label
                if not visited[k]:
                    visited[k] = True
                    queue.append(k)
        label += 1
    return labels


def fit_box(xyz):
    xy = xyz[:, :2]
    values, vectors = np.linalg.eigh(np.cov(xy.T))
    direction = vectors[:, -1]
    yaw = float(np.arctan2(direction[1], direction[0]))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    local = xy @ rotation
    low, high = local.min(axis=0), local.max(axis=0)
    center_xy = ((low + high)/2) @ rotation.T
    length, width = high-low
    if width > length:
        length, width = width, length
        yaw += np.pi/2
    yaw = (yaw + np.pi/2) % np.pi - np.pi/2
    zmin, zmax = xyz[:, 2].min(), xyz[:, 2].max()
    stability = float((values[-1] - values[0]) / max(values[-1], 1e-9))
    return {'center': [*center_xy.tolist(), float((zmin+zmax)/2)],
            'dimensions': [float(length), float(width), float(zmax-zmin)],
            'yaw': yaw, 'orientation_stability': stability}


def ground_completion(box, ground_points, plane, cfg):
    """Suggest a reversible full-height fit; never alter an unclassified cluster."""
    if not cfg.get('enabled',False) or plane is None:return
    l,w,h=box['dimensions'];x,y,z=box['center']
    if not (.2<=l<=1.6 and .15<=w<=1.25 and .4<=h<=2.6):return
    n=np.asarray(plane[:3]);d=plane[3]
    if abs(n[2])<.7:return
    nearby=ground_points[np.linalg.norm(ground_points[:,:2]-[x,y],axis=1)<max(l,w)/2+.65]
    if len(nearby)<cfg.get('min_local_ground_points',5):return
    residual=np.median(nearby@n+d)
    ground_z=(residual-d-n[0]*x-n[1]*y)/n[2]
    bottom=ground_z+cfg.get('clearance',.03);top=z+h/2;extension=z-h/2-bottom
    if not 0<extension<=cfg.get('max_extension',1.2) or top-bottom>cfg.get('max_height',2.7):return
    box['ground_completion']={'center':[x,y,float((top+bottom)/2)],'dimensions':[l,w,float(top-bottom)],
        'yaw':box['yaw'],'ground_z':float(ground_z),'extension':float(extension),'local_support':len(nearby)}
    box['flags'].append('ground_completion_available_not_applied')


def apply_ground_completion(box):
    """Only untouched pedestrian proposals; never overwrite saved human geometry."""
    suggestion=box.get('ground_completion')
    if box.get('class')!='Pedestrian' or box.get('status')!='pending' or not suggestion or box.get('observed_box'):return False
    import copy
    box['observed_box']={key:copy.deepcopy(box[key]) for key in ['center','dimensions','yaw']}
    for key in ['center','dimensions','yaw']:box[key]=copy.deepcopy(suggestion[key])
    box['flags']=[f for f in box.get('flags',[]) if f!='ground_completion_available_not_applied']+['automatic_ground_extension_inferred']
    return True


DEFAULT_OBJECT_SHAPES = {
    # Length, width and height ranges in metres. Ranges overlap because this
    # gate only asks whether a cluster could be one of the supported labels.
    'Pedestrian': ([0.15, 0.10, 0.35], [1.8, 1.4, 2.8]),
    'Car': ([1.2, 0.70, 0.50], [8.0, 3.2, 3.5]),
    'Bikes': ([0.50, 0.15, 0.35], [3.2, 1.5, 2.7]),
    'Trees': ([0.15, 0.10, 0.50], [5.0, 5.0, 5.0]),
}


def implausible_object_reason(dimensions, cfg=None):
    """Return why a cuboid cannot plausibly represent any supported label."""
    length, width, height = map(float, dimensions)
    volume = length * width * height
    if height < 0.35 or volume < 0.025:
        return 'tiny_fragment'
    if width < 0.16 and length > 1.8 and height > 0.8:
        return 'thin_vertical_plane'
    shapes = (cfg or {}).get('object_shapes', DEFAULT_OBJECT_SHAPES)
    for minimum, maximum in shapes.values():
        if np.all(np.asarray(dimensions) >= minimum) and np.all(np.asarray(dimensions) <= maximum):
            return None
    return 'no_supported_label_shape'


def propose(points, cfg):
    p = preprocess(points, cfg)
    voxels, inverse = voxelize(p[:, :3], cfg['voxel_size'])
    ground, plane = ground_mask(voxels, cfg['ground'])
    labels = np.full(len(voxels), -1, dtype=int)
    labels[~ground] = cluster(voxels[~ground], cfg['clustering'])
    original_labels = labels[inverse]
    boxes, rejected = [], []
    for label in np.unique(original_labels):
        if label < 0:
            continue
        xyz = p[original_labels == label, :3]
        if len(xyz) < cfg['clustering']['min_points']:
            continue
        box = fit_box(xyz)
        dims = np.array(box['dimensions'])
        reason = None
        if np.any(dims < cfg['box']['min_dimensions']):
            reason = 'outside_minimum_dimensions'
        elif np.any(dims > cfg['box']['max_dimensions']):
            reason = 'outside_maximum_dimensions'
        else:
            reason = implausible_object_reason(dims, cfg.get('proposal_filter'))
        if reason:
            rejected.append({'cluster': int(label), 'num_points': len(xyz),
                             'dimensions': dims.tolist(), 'reason': reason})
            continue
        stability = box.pop('orientation_stability')
        flags = ['partial_surface_extent', 'heading_ambiguous_180deg']
        if stability < 0.3:
            flags.append('unstable_orientation')
        if plane is None:
            flags.append('ground_not_found')
        box.update(id=f'box-{len(boxes):04d}', track_id=None, **{'class': cfg.get('default_class', 'Pedestrian')},
                   status='pending', class_source='user_requested_default', num_points=len(xyz), flags=flags,
                   quality=round(float(0.65*min(len(xyz)/100, 1) + 0.35*stability), 3))
        ground_completion(box,p[ground[inverse],:3],plane,cfg.get('pedestrian_completion',{}))
        apply_ground_completion(box)
        boxes.append(box)
    stats = {'raw_points': len(points), 'retained_points': len(p), 'voxel_points': len(voxels),
             'ground_voxels': int(ground.sum()), 'ground_plane': plane,
             'rejected_clusters': rejected, 'proposals': len(boxes)}
    return p, boxes, stats
