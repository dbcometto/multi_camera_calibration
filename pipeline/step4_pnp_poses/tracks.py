"""Step 4a: Tracks. Join pairwise matches into multi camera tracks.

Within each synchronized frame, verified pairwise matches are joined
(union find) into tracks: one 3D point seen by several cameras at the same
instant. A track that hits the same camera twice is inconsistent and dropped.
"""
from ..step0_data.loader import normalize_points


# ---------------------------------------------------------------- tracks
def build_tracks(feats, verified, cams_obj, frame_ids):
    """verified: {(a,b): {frame: (M,2) kp index pairs}}.

    Returns list of tracks; each track = {cam: (xn (2,), px (2,))}.
    """
    tracks = []
    for f in frame_ids:
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (a, b), per_frame in verified.items():
            m = per_frame.get(f)
            if m is None:
                continue
            for i, j in m:
                ra, rb = find((a, int(i))), find((b, int(j)))
                if ra != rb:
                    parent[ra] = rb
        groups = {}
        for node in list(parent):
            groups.setdefault(find(node), []).append(node)
        for nodes in groups.values():
            cams_in = [c for c, _ in nodes]
            if len(nodes) < 2 or len(set(cams_in)) != len(cams_in):
                continue  # inconsistent track (two keypoints in one image) -> drop
            tr = {}
            for c, k in nodes:
                px = feats[(c, f)][0][k]
                tr[c] = (normalize_points(px[None], cams_obj[c])[0], px)
            tracks.append(tr)
    return tracks
