"""Match excluded real boxes to an existing template without changing slot rules."""
from itertools import combinations

import cv2
import numpy as np

from industrial_inspection.tools.slot_group_tracker import box_containment, valid_slot_geometry

MAX_TEMPLATE_CANDIDATES = 6  # At most C(6, 4) = 15 quartets per frame.


def inconsistent_bound_ids(tracker, objects, gate, *, reused_ids=None, contour=None):
    """Use the other real slots' common motion to reject an ID at a different slot."""
    if tracker.points is None or tracker.reference_points is None:
        return set()
    by_id = {}
    for obj in tracker._candidates(objects):
        tid = obj.get('track_id')
        if obj.get('detection_source') != 'local_crop' and not obj['conflict']:
            by_id[tid] = None if tid in by_id else obj
    measured = {i: by_id[tid] for i, tid in enumerate(tracker.byte_track_ids)
                if tid is not None and by_id.get(tid) is not None}
    rejected = set()
    for index, obj in measured.items():
        if reused_ids is not None and obj['track_id'] not in reused_ids:
            continue
        if contour is not None and cv2.pointPolygonTest(contour, tuple(obj['center']), False) < 0:
            continue
        peers = [i for i in measured if i != index]
        if len(peers) < 2:
            continue
        source = tracker.reference_points[peers].astype(np.float32)
        target = np.asarray([measured[i]['center'] for i in peers], dtype=np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if matrix is None:
            continue
        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        angle = abs(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        errors = np.linalg.norm(source @ matrix[:, :2].T+matrix[:, 2]-target, axis=1)
        if not (.85 <= scale <= 1.15 and angle <= 15 and np.max(errors) <= gate*.4):
            continue
        expected = tracker.reference_points[index] @ matrix[:, :2].T+matrix[:, 2]
        if np.linalg.norm(np.asarray(obj['center'])-expected) > gate:
            rejected.add(obj['track_id'])
    return rejected


def match_excluded_quartet(ordinary, excluded, numbering, locked_ids):
    """Search all eligible boxes; ordinary boxes are not mandatory anchors."""
    candidates = [*ordinary, *excluded]
    if not excluded or len(candidates) < 4:
        return None, 'insufficient_evidence'
    if len(candidates) > MAX_TEMPLATE_CANDIDATES:
        return None, 'excess_template_candidates'
    if len({obj['track_id'] for obj in candidates}) != len(candidates):
        return None, 'ambiguous_track_ids'
    required_ids = set(locked_ids.values())
    solutions = {}
    for objects in combinations(candidates, 4):
        ids = [obj['track_id'] for obj in objects]
        if not required_ids.issubset(ids) or any(box_containment(a['xyxy'], b['xyxy']) >= .9
                for i, a in enumerate(objects) for b in objects[i+1:]):
            continue
        points = np.asarray([obj['center'] for obj in objects], dtype=float)
        if not valid_slot_geometry(points):
            continue
        order = numbering(points)
        if order is None:
            continue
        ordered = [objects[int(i)] for i in order]
        if any(ordered[index]['track_id'] != tid for index, tid in locked_ids.items()):
            continue
        solutions[tuple(obj['track_id'] for obj in ordered)] = ordered
        if len(solutions) > 1:
            return None, 'ambiguous_template_match'
    return (next(iter(solutions.values())), 'matched') if solutions else (None, 'no_template_match')
