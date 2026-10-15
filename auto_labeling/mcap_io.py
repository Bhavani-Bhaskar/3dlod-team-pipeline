"""Read ROS 2 MCAP without requiring a ROS installation."""
from collections import Counter
import numpy as np

TYPES = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def pointcloud_array(msg):
    """Respect PointCloud2 offsets, byte order, organized rows and padding."""
    fields = {f.name: f for f in msg.fields}
    if not all(k in fields for k in ('x', 'y', 'z')):
        raise ValueError('PointCloud2 requires x, y and z fields')
    names = ['x', 'y', 'z'] + (['intensity'] if 'intensity' in fields else [])
    endian = '>' if msg.is_bigendian else '<'
    formats, offsets = [], []
    for name in names:
        f = fields[name]
        if f.datatype not in TYPES or f.count != 1:
            raise ValueError(f'Unsupported scalar field: {name}')
        fmt = np.dtype(endian + TYPES[f.datatype])
        if f.offset < 0 or f.offset + fmt.itemsize > msg.point_step:
            raise ValueError(f'Invalid field offset: {name}')
        formats.append(fmt)
        offsets.append(f.offset)
    if msg.row_step < msg.width * msg.point_step:
        raise ValueError('Invalid PointCloud2 row_step')
    data = bytes(msg.data)
    if len(data) < msg.row_step * msg.height:
        raise ValueError('Truncated PointCloud2 data')
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                     'itemsize': msg.point_step})
    a = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=data,
                   strides=(msg.row_step, msg.point_step))
    return np.column_stack([a[n].ravel() for n in names]).astype(np.float32), names


def inspect_mcap(path):
    from mcap.reader import make_reader
    counts, channels = Counter(), {}
    first, last = None, None
    with open(path, 'rb') as stream:
        for schema, channel, message in make_reader(stream).iter_messages(log_time_order=False):
            counts[channel.id] += 1
            channels[channel.id] = {'topic': channel.topic, 'encoding': channel.message_encoding,
                                    'schema': schema.name if schema else None}
            first = message.log_time if first is None else min(first, message.log_time)
            last = message.log_time if last is None else max(last, message.log_time)
    return {'source': str(path), 'start_ns': first, 'end_ns': last,
            'channels': [dict(v, messages=counts[k]) for k, v in channels.items()]}


def frames(path, topic):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    with open(path, 'rb') as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, record, msg in reader.iter_decoded_messages(topics=[topic]):
            if schema.name.replace('/msg/', '/') != 'sensor_msgs/PointCloud2':
                raise ValueError(f'Topic {topic} is {schema.name}, not PointCloud2')
            points, names = pointcloud_array(msg)
            stamp = msg.header.stamp
            yield points, {'log_time_ns': record.log_time,
                           'sensor_time_ns': int(stamp.sec) * 10**9 + int(stamp.nanosec),
                           'sensor_frame': msg.header.frame_id, 'fields': names}
