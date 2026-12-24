"""Timestamped TF interpolation for compensating ego motion during association."""
from collections import defaultdict, deque
import bisect
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class PoseBuffer:
    def __init__(self, path, world_frame='odom', tolerance=0.2,
                 tf_topic='/tf', tf_static_topic='/tf_static'):
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
        self.world, self.tolerance = world_frame, tolerance * 1e9
        self.static, records = {}, defaultdict(dict)
        with open(path, 'rb') as stream:
            for _, channel, record, msg in make_reader(stream, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[tf_topic, tf_static_topic]):
                for tf in msg.transforms:
                    key = (tf.header.frame_id.lstrip('/'), tf.child_frame_id.lstrip('/'))
                    tr, q = tf.transform.translation, tf.transform.rotation
                    matrix = np.eye(4)
                    matrix[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                    matrix[:3,3] = [tr.x,tr.y,tr.z]
                    if channel.topic == tf_static_topic:
                        self.static[key] = matrix
                    else:
                        stamp = int(tf.header.stamp.sec)*10**9 + int(tf.header.stamp.nanosec)
                        records[key][stamp or record.log_time] = matrix
        self.dynamic = {k: (sorted(v), v) for k,v in records.items()}
        self.graph = defaultdict(list)
        for parent, child in set(self.static) | set(self.dynamic):
            self.graph[child].append((parent, (parent,child), False))
            self.graph[parent].append((child, (parent,child), True))

    def edge(self, key, stamp):
        if key in self.static:
            return self.static[key]
        stamps, matrices = self.dynamic[key]
        i = bisect.bisect_left(stamps, stamp)
        if i < len(stamps) and stamps[i] == stamp:
            return matrices[stamps[i]]
        if i == 0 or i == len(stamps):
            nearest = stamps[0] if i == 0 else stamps[-1]
            return matrices[nearest] if abs(nearest-stamp) <= self.tolerance else None
        a,b = stamps[i-1],stamps[i]
        if max(stamp-a,b-stamp) > self.tolerance:
            return None
        f = (stamp-a)/(b-a)
        result = np.eye(4)
        result[:3,3] = (1-f)*matrices[a][:3,3] + f*matrices[b][:3,3]
        result[:3,:3] = Slerp([0,1], Rotation.from_matrix([matrices[a][:3,:3], matrices[b][:3,:3]]))([f]).as_matrix()[0]
        return result

    def lookup(self, sensor_frame, stamp):
        queue = deque([(sensor_frame.lstrip('/'), np.eye(4))])
        visited = set()
        while queue:
            frame, transform = queue.popleft()
            if frame == self.world:
                return transform
            if frame in visited:
                continue
            visited.add(frame)
            for dest,key,invert in self.graph[frame]:
                if dest in visited:
                    continue
                matrix = self.edge(key, stamp)
                if matrix is not None:
                    queue.append((dest, (np.linalg.inv(matrix) if invert else matrix) @ transform))
        return None
