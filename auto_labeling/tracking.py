"""Conservative proposal association in a common, motion-compensated frame."""
import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    def __init__(self, cfg):
        self.cfg, self.tracks, self.next_id = cfg, {}, 1

    def update(self, boxes, time_ns, processing_to_world=None):
        if processing_to_world is None and not self.cfg['stationary_sensor']:
            for box in boxes:
                box['flags'].append('tracking_unavailable_no_pose')
            return
        t = np.eye(4) if processing_to_world is None else processing_to_world
        now = time_ns / 1e9
        self.tracks = {k: v for k, v in self.tracks.items()
                       if 0 < now-v['time'] <= self.cfg['max_gap_seconds']}
        centers = np.array([t[:3, :3] @ b['center'] + t[:3, 3] for b in boxes]).reshape(-1, 3)
        ids = list(self.tracks)
        matches = {}
        if ids and len(boxes):
            predicted = np.array([self.tracks[k]['center'] + self.tracks[k]['velocity'] * (now-self.tracks[k]['time']) for k in ids])
            distances = np.linalg.norm(predicted[:, None, :] - centers[None, :, :], axis=2)
            dims = np.array([self.tracks[k]['dimensions'] for k in ids])
            ratios = np.max(np.maximum(dims[:, None, :] / np.array([b['dimensions'] for b in boxes]),
                                       np.array([b['dimensions'] for b in boxes]) / dims[:, None, :]), axis=2)
            valid = (distances <= self.cfg['max_distance']) & (ratios < 2)
            rows, cols = linear_sum_assignment(np.where(valid, distances, 1e6))
            matches = {int(j): ids[i] for i, j in zip(rows, cols) if valid[i, j]}
        for j, box in enumerate(boxes):
            track_id = matches.get(j)
            velocity, age = np.zeros(3), 1
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
            else:
                old = self.tracks[track_id]
                velocity = 0.5*old['velocity'] + 0.5*(centers[j]-old['center'])/(now-old['time'])
                age = old['age'] + 1
            box['track_id'], box['track_age'] = track_id, age
            self.tracks[track_id] = dict(center=centers[j], velocity=velocity, time=now,
                                         dimensions=box['dimensions'], age=age)
