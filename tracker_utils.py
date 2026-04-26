# tracker_utils.py
import time
from scipy.spatial.distance import cosine

class PersistentTracker:
    """
    Stable CCTV tracker:
    - Same person keeps SAME ID while visible
    - ID does not change frame-to-frame
    """

    def __init__(self, dist_thresh=0.55, lock_time=2.5):
        self.tracks = {}   # id -> data
        self.next_id = 1
        self.dist_thresh = dist_thresh
        self.lock_time = lock_time

    def update(self, emb):
        now = time.time()

        # Reuse locked tracks
        for tid, data in self.tracks.items():
            if now < data["locked_until"]:
                data["emb"] = emb
                data["last_seen"] = now
                return tid

        # Match by embedding
        for tid, data in self.tracks.items():
            if cosine(data["emb"], emb) < self.dist_thresh:
                data["emb"] = emb
                data["last_seen"] = now
                data["locked_until"] = now + self.lock_time
                return tid

        # New ID
        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = {
            "emb": emb,
            "last_seen": now,
            "locked_until": now + self.lock_time
        }
        return tid

    def cleanup(self):
        now = time.time()
        self.tracks = {
            tid: data for tid, data in self.tracks.items()
            if now - data["last_seen"] < self.lock_time * 2
        }
