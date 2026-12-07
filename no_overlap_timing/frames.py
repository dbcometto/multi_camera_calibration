import heapq
import re
from pathlib import Path

import cv2
import numpy as np


def _stamp(msg):
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9


def _to_gray(msg, msgtype):
    if msgtype.endswith("CompressedImage"):
        return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_GRAYSCALE)
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    if msg.encoding in ("mono8", "8UC1"):
        return raw[:, : msg.width].copy()
    if msg.encoding in ("bgr8", "rgb8"):
        img = raw[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        code = cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(img, code)
    raise ValueError(f"unsupported image encoding {msg.encoding}")


def _find_topic(connections, cam, topic_fmt):
    topics = {c.topic for c in connections}
    wanted = topic_fmt.format(cam=cam)
    if wanted in topics:
        return wanted
    guesses = sorted(t for t in topics if re.search(rf"/{cam}(/|$)", t))
    if not guesses:
        raise ValueError(f"no image topic found for {cam}; topics in bag: {sorted(topics)}")
    compressed = [t for t in guesses if t.endswith("compressed")]
    return (compressed or guesses)[0]


def bag_frames(bag_paths, cams, start=0.0, duration=None,
               topic_fmt="/alphasense_driver_ros/{cam}/compressed"):
    # yields (cam, stamp_seconds, gray_image) in recording order
    from rosbags.highlevel import AnyReader
    try:
        from rosbags.typesys import Stores, get_typestore
        kwargs = {"default_typestore": get_typestore(Stores.ROS1_NOETIC)}
    except ImportError:
        kwargs = {}

    with AnyReader([Path(p) for p in bag_paths], **kwargs) as reader:
        topic_to_cam = {_find_topic(reader.connections, cam, topic_fmt): cam for cam in cams}
        conns = [c for c in reader.connections if c.topic in topic_to_cam]
        t_begin = reader.start_time * 1e-9 + start
        t_end = None if duration is None else t_begin + duration
        # jump straight to the requested window instead of scanning from the start of the bag
        start_ns = reader.start_time + max(int((start - 1.0) * 1e9), 0)
        stop_ns = None if duration is None else reader.start_time + int((start + duration + 2.0) * 1e9)
        try:
            messages = reader.messages(connections=conns, start=start_ns, stop=stop_ns)
        except TypeError:
            messages = reader.messages(connections=conns)
        for conn, bag_ns, raw in messages:
            if t_end is not None and bag_ns * 1e-9 > t_end + 1.0:
                break
            msg = reader.deserialize(raw, conn.msgtype)
            t = _stamp(msg)
            if t < t_begin or (t_end is not None and t > t_end):
                continue
            yield topic_to_cam[conn.topic], t, _to_gray(msg, conn.msgtype)


def _folder_stream(cam, folder):
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    stamped = []
    for p in files:
        stem = p.stem
        t = int(stem) * 1e-9 if stem.isdigit() and len(stem) >= 16 else float(stem)
        stamped.append((t, p))
    for t, p in sorted(stamped):
        yield t, cam, p


def folder_frames(root, cams, start=0.0, duration=None):
    # expects root/<cam>/<timestamp>.png, timestamp in nanoseconds or decimal seconds
    streams = [_folder_stream(cam, Path(root) / cam) for cam in cams]
    t_begin = None
    for t, cam, path in heapq.merge(*streams):
        if t_begin is None:
            t_begin = t + start
        if t < t_begin:
            continue
        if duration is not None and t > t_begin + duration:
            break
        yield cam, t, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
