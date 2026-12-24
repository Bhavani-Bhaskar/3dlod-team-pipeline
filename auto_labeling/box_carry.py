"""Offer manually drawn boxes from the preceding reviewed frame for adjustment."""
from __future__ import annotations

from copy import deepcopy


def manual_box(box):
    flags=set(box.get('flags') or [])
    # Newer reviews store an explicit per-box choice. Legacy manual boxes did
    # not have this field, so retain their original carry-forward behavior.
    if 'propagate_to_next' in box:
        return bool(box.get('propagate_to_next'))
    return str(box.get('id','')).startswith('manual-') or bool({'human_drawn','human_propagated','human_added'}&flags)


def carry_actions(previous, source_frame=None):
    """Describe manual additions/updates/deletions that belong in the next frame."""
    if not previous or not previous.get('review_complete'):return []
    actions=[]
    for source in previous.get('objects',[]):
        if not manual_box(source) or source.get('status') not in ('accepted','deleted'):continue
        actions.append({'action':'delete' if source['status']=='deleted' else 'upsert',
                        'box':deepcopy(source),'source_frame':source_frame or previous.get('frame'),
                        'source_revision':previous.get('revision')})
    return actions


def apply_carry_actions(record, actions):
    """Apply temporal edits without touching unrelated clustering proposals."""
    existing={box['id']:box for box in record.get('objects',[])};changed=0
    for action in actions:
        source=action['box'];target=existing.get(source['id']);revision=action.get('source_revision')
        if action['action']=='delete':
            if target is None:continue
            if target.get('status')!='deleted':target['status']='deleted';changed+=1
            target['propagated_from_revision']=revision
            target['flags']=list(dict.fromkeys([*(target.get('flags') or []),'human_propagated','human_propagated_deletion']))
            continue
        flags=list(dict.fromkeys([*(source.get('flags') or []),'human_propagated']))
        if target is None:
            target=deepcopy(source);target['status']='pending';target['flags']=flags
            target['review_priority']='uncertain';target['num_points']=None
            record['objects'].append(target);existing[target['id']]=target;changed+=1
        else:
            core=['center','dimensions','yaw','class']
            differs=any(target.get(key)!=source.get(key) for key in core) or target.get('status')=='deleted'
            for key in core:target[key]=deepcopy(source[key])
            target['flags']=flags;target['num_points']=None
            if differs:target['status']='pending';target['review_priority']='uncertain';changed+=1
        target['carried_from_frame']=action.get('source_frame')
        target['propagated_from_revision']=revision
    if changed:record['review_complete']=False
    return record,changed


def carry_manual_boxes(record, previous):
    """Add pending copies only when this frame has no saved review yet."""
    if not previous or not previous.get('review_complete') or record.get('review_complete'):
        return record
    actions=[a for a in carry_actions(previous) if a['action']=='upsert']
    return apply_carry_actions(record,actions)[0]
