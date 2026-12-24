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


def cluster(xyz, cfg, debug=False, max_debug_edges=8000):
    """DBSCAN with symmetric distance-adaptive neighborhoods, bounded memory."""
    n = len(xyz)
    labels = np.full(n, -1, dtype=int)
    if not n:
        return (labels, np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=float)) if debug else labels
    tree = cKDTree(xyz)
    radii = np.minimum(cfg['max_eps'], cfg['eps'] + cfg['range_scale'] * np.linalg.norm(xyz[:, :2], axis=1))
    visited = np.zeros(n, dtype=bool)
    debug_edges = set()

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
                if debug and int(k) != j and len(debug_edges) < max_debug_edges:
                    debug_edges.add((min(j, int(k)), max(j, int(k))))
                if labels[k] == -1:
                    labels[k] = label
                if not visited[k]:
                    visited[k] = True
                    queue.append(k)
        label += 1
    if debug:
        edges = np.asarray(sorted(debug_edges), dtype=np.int32).reshape(-1, 2)
        return labels, edges, radii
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


def box_local_coordinates(points, box):
    """Return point coordinates in an oriented box's length/width/height axes."""
    xyz=np.asarray(points,dtype=float)[:,:3]
    center=np.asarray(box['center'],dtype=float);yaw=float(box['yaw'])
    delta=xyz-center;c,s=np.cos(yaw),np.sin(yaw)
    return np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1],delta[:,2]))


def points_inside_box(points, box, margin=0.0):
    half=np.asarray(box['dimensions'],dtype=float)/2+float(margin)
    return np.all(np.abs(box_local_coordinates(points,box))<=half+1e-9,axis=1)


def non_ground_mask(points, plane, clearance=.06):
    """Remove only a thin band around the fitted ground plane, retaining feet."""
    xyz=np.asarray(points,dtype=float)[:,:3]
    if plane is None:return np.ones(len(xyz),dtype=bool)
    normal=np.asarray(plane[:3],dtype=float);norm=np.linalg.norm(normal)
    if norm<1e-9:return np.ones(len(xyz),dtype=bool)
    return np.abs(xyz@normal+float(plane[3]))/norm>clearance


def count_points_in_box(points, box, plane=None):
    """Count retained non-ground LiDAR points contained by an oriented cuboid."""
    xyz=np.asarray(points,dtype=float)[:,:3]
    finite=np.isfinite(xyz).all(axis=1)
    return int(np.count_nonzero(finite & points_inside_box(xyz,box) & non_ground_mask(xyz,plane)))


FIT_FACE_EXPANSION = {
    # Maximum change per face in metres. These limits prevent a local fit from
    # swallowing a neighbouring object even when the point cloud is sparse.
    'Pedestrian': np.array([.18,.15,.22]),
    'Car': np.array([.35,.25,.22]),
    'Bikes': np.array([.25,.20,.22]),
    'Trees': np.array([.35,.35,.40]),
}


def fit_box_to_object_points(points, box, other_boxes=(), plane=None):
    """Expand one box slightly to connected, non-ground support points.

    Geometry and yaw stay fixed. Each face may grow only by a class-specific
    cap. Points assigned to a neighbouring reviewed box are excluded, which is
    especially important for pedestrians standing close together.
    """
    xyz=np.asarray(points,dtype=float)[:,:3]
    finite=np.isfinite(xyz).all(axis=1);xyz=xyz[finite]
    if len(xyz)<3:return {'changed':False,'reason':'Not enough finite points'}
    original=np.asarray(box['dimensions'],dtype=float);half=original/2
    caps=FIT_FACE_EXPANSION.get(box.get('class'),np.array([.15,.15,.20]))
    local=box_local_coordinates(xyz,box)
    inside=np.all(np.abs(local)<=half+.015,axis=1)
    candidate=np.all(np.abs(local)<=half+caps,axis=1)&non_ground_mask(xyz,plane)

    # In overlap regions, assign a point to the box with the smaller normalized
    # distance. This avoids merging two pedestrians whose cuboids nearly touch.
    selected_distance=np.sum((local/np.maximum(half,.05))**2,axis=1)
    for other in other_boxes:
        if other is box or other.get('id')==box.get('id') or other.get('status')=='deleted':continue
        other_local=box_local_coordinates(xyz,other);other_half=np.asarray(other['dimensions'],dtype=float)/2
        in_other=np.all(np.abs(other_local)<=other_half+.03,axis=1)
        other_distance=np.sum((other_local/np.maximum(other_half,.05))**2,axis=1)
        candidate&=~(in_other&(other_distance<selected_distance))

    candidate_ids=np.flatnonzero(candidate)
    if not len(candidate_ids) or not np.any(inside[candidate_ids]):
        return {'changed':False,'reason':'No connected object points inside the selected box'}
    cloud=xyz[candidate_ids];tree=cKDTree(cloud)
    ranges=np.linalg.norm(cloud[:,:2],axis=1)
    radii=np.minimum(.42,.20+.004*ranges)
    seeds=list(np.flatnonzero(inside[candidate_ids]));seen=np.zeros(len(cloud),dtype=bool);queue=deque(seeds)
    seen[seeds]=True
    while queue:
        i=queue.popleft();near=tree.query_ball_point(cloud[i],radii[i])
        for j in near:
            if not seen[j] and np.linalg.norm(cloud[j]-cloud[i])<=min(radii[i],radii[j])+1e-10:
                seen[j]=True;queue.append(j)
    support_local=local[candidate_ids[seen]]
    outside=np.any(np.abs(support_local)>half+.01,axis=1)
    if np.count_nonzero(outside)<2:
        return {'changed':False,'reason':'The selected box already contains the connected object points'}
    if len(support_local)>=20:
        low=np.percentile(support_local,.5,axis=0);high=np.percentile(support_local,99.5,axis=0)
    else:low=support_local.min(axis=0);high=support_local.max(axis=0)
    margin=np.array([.025,.025,.025])
    new_low=np.minimum(-half,np.maximum(low-margin,-half-caps))
    new_high=np.maximum(half,np.minimum(high+margin,half+caps))
    maximum=np.asarray(DEFAULT_OBJECT_SHAPES.get(box.get('class'),([0,0,0],[np.inf]*3))[1],dtype=float)
    # Apply class maxima only to new expansion. A reviewer may intentionally
    # retain a larger box, so fitting must never shrink an existing dimension.
    for axis in range(3):
        left=max(0.0,-half[axis]-new_low[axis]);right=max(0.0,new_high[axis]-half[axis])
        budget=max(0.0,maximum[axis]-original[axis])
        if left+right>budget and left+right>0:
            ratio=budget/(left+right);left*=ratio;right*=ratio
            new_low[axis]=-half[axis]-left;new_high[axis]=half[axis]+right
    dimensions=np.maximum(original,new_high-new_low)
    offset=(new_low+new_high)/2;c,s=np.cos(float(box['yaw'])),np.sin(float(box['yaw']))
    center=np.asarray(box['center'],dtype=float)+[c*offset[0]-s*offset[1],s*offset[0]+c*offset[1],offset[2]]
    changed=bool(np.any(dimensions-original>.005))
    return {'changed':changed,'reason':None if changed else 'No safe expansion was needed',
            'center':center.tolist(),'dimensions':dimensions.tolist(),
            'support_points':int(len(support_local)),'added_points':int(np.count_nonzero(outside)),
            'before_dimensions':original.tolist()}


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


def propose(points, cfg, debug=False):
    p = preprocess(points, cfg)
    voxels, inverse = voxelize(p[:, :3], cfg['voxel_size'])
    ground, plane = ground_mask(voxels, cfg['ground'])
    labels = np.full(len(voxels), -1, dtype=int)
    cluster_points = voxels[~ground]
    if debug:
        cluster_labels, cluster_edges, cluster_radii = cluster(cluster_points, cfg['clustering'], debug=True)
    else:
        cluster_labels = cluster(cluster_points, cfg['clustering'])
    labels[~ground] = cluster_labels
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
        box.update(id=f'box-{len(boxes):04d}', cluster_label=int(label), track_id=None, **{'class': cfg.get('default_class', 'Pedestrian')},
                   status='pending', class_source='user_requested_default', num_points=len(xyz), flags=flags,
                   quality=round(float(0.65*min(len(xyz)/100, 1) + 0.35*stability), 3))
        ground_completion(box,p[ground[inverse],:3],plane,cfg.get('pedestrian_completion',{}))
        apply_ground_completion(box)
        boxes.append(box)
    stats = {'raw_points': len(points), 'retained_points': len(p), 'voxel_points': len(voxels),
             'ground_voxels': int(ground.sum()), 'ground_plane': plane,
             'rejected_clusters': rejected, 'proposals': len(boxes)}
    if debug:
        point_ground = ground[inverse]
        return p, boxes, stats, {
            'ground_points': p[point_ground, :3],
            'object_points': p[~point_ground, :3],
            'cluster_points': cluster_points,
            'cluster_labels': cluster_labels,
            'cluster_radii': cluster_radii,
            'cluster_edges': cluster_edges,
        }
    return p, boxes, stats
