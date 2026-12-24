"""Experimental bottom-up point-structure analysis for tree-like LiDAR returns.

This is deliberately separate from the production DBSCAN proposal path.  It builds
one rooted scene graph with a virtual ground root, then cuts weak/long parent links
to expose connected subtrees that can be inspected as box candidates.
"""
from collections import defaultdict, deque
import math
import numpy as np
from scipy.spatial import cKDTree


DEFAULTS = {
    'voxel_size': 0.10,
    'parent_radius': 1.20,
    'vertical_weight': 0.35,
    'ground_band': 0.18,
    'minimum_height': 0.08,
    'cut_edge': 0.95,
    'cut_vertical_jump': 0.75,
    'min_cluster_points': 8,
    'max_nodes': 3500,
}


def _number(config, key, low, high):
    value = float(config.get(key, DEFAULTS[key]))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{key} must be between {low} and {high}')
    return value


def validate_structure_config(config=None):
    cfg = dict(DEFAULTS);cfg.update(config or {})
    for key, low, high in [
        ('voxel_size', .02, .5), ('parent_radius', .20, 5),
        ('vertical_weight', 0, 3), ('ground_band', .02, 1),
        ('minimum_height', 0, 2), ('cut_edge', .15, 5),
        ('cut_vertical_jump', .10, 3), ('min_cluster_points', 2, 500),
        ('max_nodes', 100, 8000),
    ]:
        cfg[key] = int(_number(cfg,key,low,high)) if key in ('min_cluster_points','max_nodes') else _number(cfg,key,low,high)
    return cfg


def _ground_height(points, plane):
    if isinstance(plane,(list,tuple)) and len(plane)==4 and abs(float(plane[2]))>1e-9:
        normal=np.asarray(plane[:3],dtype=float); offset=float(plane[3])
        return (-(points[:,0]*normal[0]+points[:,1]*normal[1]+offset)/normal[2]).astype(float)
    return np.full(len(points),float(np.percentile(points[:,2],8) if len(points) else 0),dtype=float)


def _voxel_means(points,size):
    if len(points)==0:return points.copy()
    keys=np.floor(points/size).astype(np.int64)
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    count=np.bincount(inverse)
    return np.column_stack([np.bincount(inverse,weights=points[:,d])/count for d in range(3)])


def _limit_nodes(points,max_nodes):
    if len(points)<=max_nodes:return points
    # Deterministic spatial sampling preserves the whole scene envelope.
    order=np.lexsort((points[:,1],points[:,0],points[:,2]))
    picks=np.linspace(0,len(order)-1,max_nodes,dtype=int)
    return points[order[picks]]


def _bottom_up_parent_graph(points,levels,cfg):
    """Attach every node to a lower nearby node, with virtual root index n."""
    n=len(points);virtual=n;parents=np.full(n,virtual,dtype=np.int32);lengths=np.zeros(n,dtype=float)
    order=np.argsort(levels)
    tree=cKDTree(points)
    for position,i in enumerate(order):
        if position==0:continue
        radius=cfg['parent_radius']
        nearby=tree.query_ball_point(points[i],radius)
        lower=[j for j in nearby if j!=i and levels[j] < levels[i]-1e-4]
        if not lower:
            # A wider fallback avoids orphaning a sparse branch, but still keeps
            # the edge visibly weak so it can be cut during pruning.
            nearby=tree.query_ball_point(points[i],radius*2.0)
            lower=[j for j in nearby if j!=i and levels[j] < levels[i]-1e-4]
        if lower:
            delta=points[lower]-points[i]
            distances=np.linalg.norm(delta,axis=1)
            vertical=levels[i]-levels[np.asarray(lower)]
            scores=distances+cfg['vertical_weight']*vertical
            parent=int(lower[int(np.argmin(scores))]);parents[i]=parent;lengths[i]=float(distances[int(np.argmin(scores))])
    return parents,lengths,virtual


def _subtree_labels(parents,lengths,points,levels,cfg):
    n=len(points);virtual=n;children=defaultdict(list)
    for child,parent in enumerate(parents):children[int(parent)].append(child)
    labels=np.full(n,-1,dtype=np.int32);cluster_roots=[];next_label=0
    queue=deque((child,-1) for child in children[virtual])
    while queue:
        node,inherited=queue.popleft();parent=int(parents[node])
        cut=True if parent>=n else (inherited<0 or lengths[node]>cfg['cut_edge'] or levels[node]-levels[parent] > cfg['cut_vertical_jump'])
        label=next_label if cut else inherited
        if cut:
            cluster_roots.append(node);next_label+=1
        labels[node]=label
        queue.extend((child,label) for child in children[node])
    # Parent ordering is bottom-up, so every node should have been visited. Any
    # numerical orphan is retained as its own cluster rather than discarded.
    for node in np.flatnonzero(labels<0):
        labels[node]=next_label;cluster_roots.append(int(node));next_label+=1
    return labels,cluster_roots


def _box(points,label,root,ground,cfg):
    xyz=points;xy=xyz[:,:2]
    if len(xyz)>=3:
        covariance=np.cov(xy.T);values,vectors=np.linalg.eigh(covariance);direction=vectors[:,int(np.argmax(values))]
        yaw=float(np.arctan2(direction[1],direction[0]));c,s=np.cos(yaw),np.sin(yaw)
        local=np.column_stack([c*xy[:,0]+s*xy[:,1],-s*xy[:,0]+c*xy[:,1]])
    else:
        yaw=0.;local=xy
    low=local.min(axis=0);high=local.max(axis=0);length,width=high-low
    center_xy=np.array([(low[0]+high[0])/2,(low[1]+high[1])/2])
    center_xy=np.array([np.cos(yaw)*center_xy[0]-np.sin(yaw)*center_xy[1],np.sin(yaw)*center_xy[0]+np.cos(yaw)*center_xy[1]])
    zmin,zmax=float(xyz[:,2].min()),float(xyz[:,2].max())
    dims=np.array([max(length,1e-3),max(width,1e-3),max(zmax-zmin,1e-3)])
    base=float(np.percentile(ground,10));height=max(0.,float(np.percentile(ground,90)-base))
    return {'id':f'structure-{int(label):04d}','cluster':int(label),'root_node':int(root),
            'center':[float(center_xy[0]),float(center_xy[1]),float((zmin+zmax)/2)],
            'dimensions':dims.tolist(),'yaw':yaw,'num_points':int(len(xyz)),
            'ground_base_z':base,'height_span':height,
            'point_density':float(len(xyz)/max(np.prod(dims),1e-6))}


def build_tree_structure(points,ground_plane=None,config=None):
    """Build a virtual-root bottom-up graph and return inspectable subtrees.

    The returned ``edges`` use node indices; ``root_index`` is the virtual ground
    node.  ``clusters`` are graph subtrees after weak parent links are cut, not
    DBSCAN components.  This function never writes files or changes annotations.
    """
    cfg=validate_structure_config(config);raw=np.asarray(points,dtype=float)
    if raw.ndim!=2 or raw.shape[1]<3:raise ValueError('points must be an N×3 or N×4 array')
    raw=raw[np.isfinite(raw[:,:3]).all(axis=1),:3]
    if len(raw)<cfg['min_cluster_points']:return {'points':[], 'edges':[], 'root_edges':[], 'cluster_labels':[], 'clusters':[], 'root_index':0,'root_point':[0.,0.,0.],'stats':{'input_points':len(raw),'nodes':0,'clusters':0}}
    heights=_ground_height(raw,ground_plane);above=heights+cfg['ground_band'] < raw[:,2]
    candidates=raw[above]
    if len(candidates)==0:candidates=raw
    nodes=_limit_nodes(_voxel_means(candidates,cfg['voxel_size']),cfg['max_nodes'])
    node_ground=_ground_height(nodes,ground_plane)
    node_levels=nodes[:,2]-node_ground
    parents,lengths,virtual=_bottom_up_parent_graph(nodes,node_levels,cfg)
    labels,roots=_subtree_labels(parents,lengths,nodes,node_levels,cfg)
    edges=[[int(parent),int(child),round(float(lengths[child]),4)] for child,parent in enumerate(parents) if int(parent)!=virtual]
    clusters=[]
    for label,root in enumerate(roots):
        ids=np.flatnonzero(labels==label)
        if len(ids)<cfg['min_cluster_points']:continue
        clusters.append(_box(nodes[ids],label,int(root),node_ground[ids],cfg))
    keep={item['cluster'] for item in clusters};mask=np.isin(labels,list(keep)) if keep else np.zeros(len(labels),dtype=bool)
    remap={old:i for i,old in enumerate(np.flatnonzero(mask))};visible_edges=[]
    for parent,child,length in edges:
        if parent in remap and child in remap:visible_edges.append([remap[parent],remap[child],length])
    visible=nodes[mask]
    root_index=len(visible)
    root_edges=[[root_index,remap[root],0.] for root in roots if root in remap]
    root_point=[float(np.mean(visible[:,0])),float(np.mean(visible[:,1])),float(np.min(node_ground[mask]))] if len(visible) else [0.,0.,0.]
    return {'points':visible.tolist(),'edges':visible_edges,'root_edges':root_edges,'cluster_labels':labels[mask].astype(int).tolist(),
            'clusters':clusters,'root_index':root_index,'root_point':root_point,
            'stats':{'input_points':int(len(raw)),'non_ground_points':int(len(candidates)),'nodes':int(len(visible)),
                     'clusters':int(len(clusters)),'pruned_edges':int(len(edges)-len(visible_edges)),
                     'virtual_ground_root':True,'config':cfg}}
