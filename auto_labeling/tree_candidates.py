"""Conservative tree-candidate filtering for the review gallery.

This module does not modify labels. It uses the pedestrian CSV as a measured
size reference, then applies transparent geometric checks to bottom-up graph
subtrees before presenting them for human review.
"""
import csv
import math
from pathlib import Path

import numpy as np


TREE_CANDIDATE_DEFAULTS = {
    'min_points': 40,
    'min_height': 0.8,
    'max_height': 6.0,
    'min_horizontal_span': 0.30,
    'max_horizontal_span': 8.0,
    'ground_tolerance': 0.55,
    'max_linearity': 12.0,
    'max_vertical_ratio': 8.0,
    'pedestrian_margin': 0.05,
    # Explicit, opt-in exception for a reviewed tree that overlaps a pedestrian
    # reference. It is still required to be outside the pedestrian size envelope
    # and within this bounded ground-contact tolerance.
    'allow_pedestrian_tree_exception': False,
    'tree_exception_ground_tolerance': 1.25,
}


def pedestrian_profile(path):
    """Return robust pedestrian dimensions from the supplied CSV."""
    values={key:[] for key in ('length','width','height','num_points')}
    path=Path(path) if path else None
    if path is not None and path.exists():
        with path.open(newline='') as handle:
            for row in csv.DictReader(handle):
                for key in values:
                    try:value=float(row[key])
                    except (KeyError,TypeError,ValueError):continue
                    if math.isfinite(value):values[key].append(value)
    if not values['length']:
        return {'source':None,'count':0,'dimensions':{}}
    dimensions={}
    for key in ('length','width','height'):
        array=np.asarray(values[key],dtype=float)
        dimensions[key]={
            'q05':float(np.quantile(array,.05)),
            'median':float(np.quantile(array,.50)),
            'mean':float(np.mean(array)),
            'q95':float(np.quantile(array,.95)),
        }
    return {'source':str(path),'count':len(values['length']),'dimensions':dimensions}


def validate_tree_candidate_config(config=None):
    result=dict(TREE_CANDIDATE_DEFAULTS);result.update(config or {})
    ranges={
        'min_points':(5,5000,int), 'min_height':(0,20,float),
        'max_height':(.1,30,float), 'min_horizontal_span':(0,20,float),
        'max_horizontal_span':(.1,50,float), 'ground_tolerance':(0,5,float),
        'max_linearity':(1,100,float), 'max_vertical_ratio':(1,100,float),
        'pedestrian_margin':(0,1,float), 'tree_exception_ground_tolerance':(0,5,float),
    }
    for key,(low,high,kind) in ranges.items():
        value=result[key]
        if isinstance(value,bool):raise ValueError(f'{key} must be numeric')
        value=kind(value)
        if not math.isfinite(value) or not low<=value<=high:raise ValueError(f'{key} must be between {low} and {high}')
        result[key]=value
    result['allow_pedestrian_tree_exception']=bool(result.get('allow_pedestrian_tree_exception',False))
    if result['max_height']<=result['min_height']:raise ValueError('max_height must exceed min_height')
    if result['max_horizontal_span']<=result['min_horizontal_span']:raise ValueError('max_horizontal_span must exceed min_horizontal_span')
    return result


def _range_with_margin(profile, key, margin):
    item=profile.get('dimensions',{}).get(key)
    if not item:return None
    return (item['q05']*(1-margin),item['q95']*(1+margin))


def _pca_metrics(points):
    if len(points)<3:return {'linearity':float('inf'),'vertical_ratio':float('inf'),'horizontal_span':0.0}
    centered=points-points.mean(axis=0)
    values=np.sort(np.linalg.eigvalsh(np.cov(centered.T)))[::-1]
    linearity=float(values[0]/max(values[1]+values[2],1e-9))
    horizontal_span=float(np.linalg.norm(points[:,:2].max(axis=0)-points[:,:2].min(axis=0)))
    zspan=float(points[:,2].max()-points[:,2].min())
    return {'linearity':linearity,'vertical_ratio':float(zspan/max(horizontal_span,.05)),'horizontal_span':horizontal_span}


def _box_local(points, box):
    """Return points in an oriented box's local coordinates."""
    center=np.asarray(box.get('center',[0,0,0]),dtype=float)
    dimensions=np.asarray(box.get('dimensions',[0,0,0]),dtype=float)
    yaw=float(box.get('yaw',0) or 0)
    delta=np.asarray(points,dtype=float)-center
    c,s=np.cos(yaw),np.sin(yaw)
    return np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1],delta[:,2])),dimensions


def _pedestrian_reference_match(points, candidate_box, pedestrian_boxes, margin=.12):
    """Match a subtree to a same-frame pedestrian box from the safe preparation."""
    if len(points)==0 or not pedestrian_boxes:return []
    candidate_center=np.asarray(candidate_box.get('center',[0,0,0]),dtype=float)
    matches=[]
    for pedestrian in pedestrian_boxes:
        local,dimensions=_box_local(np.vstack((candidate_center,np.asarray(points,dtype=float))),pedestrian)
        half=np.maximum(dimensions/2,1e-6)
        inside=np.all(np.abs(local)<=half+margin,axis=1)
        center_inside=bool(inside[0]);point_overlap_ratio=float(np.mean(inside[1:]))
        if center_inside or point_overlap_ratio>=.20:
            matches.append({'id':pedestrian.get('id'),'center_inside':center_inside,
                            'point_overlap_ratio':round(point_overlap_ratio,4)})
    return matches


def classify_tree_subtrees(structure,profile,config=None,pedestrian_boxes=None):
    """Attach transparent acceptance/rejection reasons to graph subtrees.

    ``pedestrian_boxes`` must come from the same MCAP/frame as ``structure``.
    They are reference labels only; this function never changes source data.
    """
    cfg=validate_tree_candidate_config(config)
    points=np.asarray(structure.get('points',[]),dtype=float)
    labels=np.asarray(structure.get('cluster_labels',[]),dtype=int)
    candidates=[]
    pedestrian_ranges={key:_range_with_margin(profile,key,cfg['pedestrian_margin']) for key in ('length','width','height')}
    for box in structure.get('clusters',[]):
        cluster=int(box['cluster']);cluster_points=points[labels==cluster] if len(points)==len(labels) else np.empty((0,3))
        metrics=_pca_metrics(cluster_points)
        dimensions=[float(value) for value in box.get('dimensions',[0,0,0])]
        bottom=float(box['center'][2])-dimensions[2]/2
        ground=float(box.get('ground_base_z',bottom));ground_error=bottom-ground
        metrics.update({
            'num_points':int(len(cluster_points)),
            'length_m':dimensions[0],'width_m':dimensions[1],'height_m':dimensions[2],
            'ground_contact_error_m':ground_error,
            'point_density':float(box.get('point_density',0)),
        })
        pedestrian_matches=_pedestrian_reference_match(cluster_points,box,pedestrian_boxes or [])
        pedestrian_like=all(pedestrian_ranges[key] is not None and pedestrian_ranges[key][0]<=dimensions[index]<=pedestrian_ranges[key][1]
                            for index,key in enumerate(('length','width','height')))
        reasons=[];exception_applied=False
        exception_eligible=bool(cfg['allow_pedestrian_tree_exception'] and pedestrian_matches and not pedestrian_like and abs(ground_error)<=cfg['tree_exception_ground_tolerance'])
        if pedestrian_matches and not exception_eligible:reasons.append('safe_pedestrian_reference_match')
        if pedestrian_like:reasons.append('pedestrian_like_dimensions')
        if len(cluster_points)<cfg['min_points']:reasons.append('too_few_points')
        if dimensions[2]<cfg['min_height']:reasons.append('too_short')
        if dimensions[2]>cfg['max_height']:reasons.append('too_tall')
        if metrics['horizontal_span']<cfg['min_horizontal_span'] or metrics['horizontal_span']>cfg['max_horizontal_span']:reasons.append('horizontal_span_out_of_range')
        if abs(ground_error)>cfg['ground_tolerance'] and not exception_eligible:reasons.append('floating_or_below_ground')
        if metrics['linearity']>cfg['max_linearity']:reasons.append('pole_like_linearity')
        if metrics['vertical_ratio']>cfg['max_vertical_ratio']:reasons.append('pole_like_vertical_ratio')
        metrics['pedestrian_reference_matches']=pedestrian_matches
        exception_applied=exception_eligible
        candidates.append({
            'id':box['id'],'cluster':cluster,'box':box,'metrics':metrics,
            'accepted':not reasons,'reasons':reasons,
            'automatic_tree_exception':exception_applied,
            'points':cluster_points.tolist(),
        })
    return candidates,cfg
