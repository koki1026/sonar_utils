import numpy as np
from pathlib import Path
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
from tqdm import tqdm

def get_scan_generator(bag_path, topic="/scan", every=1, max_frames=0):
    """
    Yields (t_sec, scan_msg) from bag.
    """
    bag_path = Path(bag_path)
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with Reader(str(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            topics = sorted({c.topic for c in reader.connections})
            raise RuntimeError(f"Topic '{topic}' not found in {bag_path}.\nAvailable: {topics}")

        msgtype = conns[0].msgtype
        
        # Count total messages for progress bar (optional optimization: skip count if slow)
        total_msgs = reader.message_count
        
        i = 0
        frame_count = 0
        
        for conn, t, raw in tqdm(reader.messages(connections=conns), total=total_msgs, desc="Reading bag"):
            if i % every != 0:
                i += 1
                continue
            
            scan = typestore.deserialize_cdr(raw, msgtype)
            t_sec = t * 1e-9
            
            yield t_sec, scan
            
            i += 1
            frame_count += 1
            if max_frames > 0 and frame_count >= max_frames:
                break
