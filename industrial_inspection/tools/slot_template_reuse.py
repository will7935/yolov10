"""Match excluded real boxes to an existing template without changing slot rules."""
from itertools import combinations, permutations

import cv2
import numpy as np

from industrial_inspection.tools.slot_group_tracker import box_containment, valid_slot_geometry
from industrial_inspection.tools.slot_template_limits import TemplateMatchLimits
from industrial_inspection.tools import slot_process_config as process_config

MAX_TEMPLATE_CANDIDATES = 6  # At most C(6, 4) = 15 quartets per frame.


def match_excluded_triplet(support, excluded, reference, numbering, contour, *, fit_ratio=None,
                           calibration=None, limits=None):
    """Find one candidate AND one role assignment using a proper similarity fit.

    Three points cannot validate a free affine fit: it interpolates any triangle.
    Translation, uniform scale and proper rotation leave a measurable residual.
    """
    if len(support) != 2 or not excluded or reference is None or not valid_slot_geometry(reference):
        return None, 'insufficient_triplet_evidence'
    objects = [*support, *excluded]
    if len(objects) > MAX_TEMPLATE_CANDIDATES:
        return None, 'excess_template_candidates'
    ids = [obj.get('track_id') for obj in objects]
    if None in ids or len(set(ids)) != len(ids):
        return None, 'ambiguous_track_ids'
    reference = np.asarray(reference, dtype=float)
    limits = limits or TemplateMatchLimits.from_config()
    if fit_ratio is None:
        fit_ratio = process_config.TEMPLATE_TRIPLET_MAX_ERROR_RATIO
    fit_reference = reference if calibration is None else calibration.project(reference)
    solutions = []
    for candidate in excluded:
        measured = [*support, candidate]
        if any(box_containment(a['xyxy'], b['xyxy']) >= .9
               for i, a in enumerate(measured) for b in measured[i+1:]):
            continue
        target = np.asarray([obj['center'] for obj in measured], dtype=float)
        if calibration is not None:
            target = calibration.project(target)
        target_mean = target.mean(axis=0)
        for roles in permutations(range(4), 3):
            source = fit_reference[list(roles)]
            source_mean = source.mean(axis=0)
            centered = source-source_mean
            u, singular, vt = np.linalg.svd(centered.T @ (target-target_mean))
            rotation = u @ vt
            if np.linalg.det(rotation) <= 0:
                continue
            scale = singular.sum()/np.sum(centered**2)
            if not limits.minimum_scale <= scale <= limits.maximum_scale:
                continue
            layout = (fit_reference-source_mean) @ (scale*rotation)+target_mean
            angle = float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0])))
            if abs(angle) > limits.angle_tolerance_degrees:
                continue
            allowed, bounds = limits.review(fit_reference, layout, scale)
            if not allowed:
                continue
            spacing = np.min(np.linalg.norm(layout[:, None]-layout[None, :], axis=2)
                             [np.triu_indices(4, 1)])
            error = float(np.max(np.linalg.norm(layout[list(roles)]-target, axis=1)))
            if error > spacing*fit_ratio:
                continue
            if calibration is not None:
                layout = calibration.unproject(layout)
            camera_error = float(np.max(np.linalg.norm(
                layout[list(roles)]-np.asarray([obj['center'] for obj in measured]), axis=1)))
            missing = next(i for i in range(4) if i not in roles)
            if cv2.pointPolygonTest(contour, tuple(layout[missing]), False) < 0:
                continue
            order = numbering(layout)
            if order is None or not np.array_equal(order, np.arange(4)):
                continue
            solutions.append(dict(candidate=candidate, roles=roles,
                missing_slot_id=missing+1, layout=layout, fit_error_px=camera_error,
                transform_diagnostic=dict(bounds, clockwise_degrees=angle, scale=float(scale),
                    fit_error_ratio=error/spacing, maximum_error_ratio=fit_ratio)))
    if len(solutions) != 1:
        return None, 'ambiguous_triplet_match' if solutions else 'no_triplet_template_match'
    return solutions[0], 'matched'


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


def match_excluded_quartet(ordinary, excluded, numbering, locked_ids, *, old_ids=()):
    """Keep admitted boxes and use the fewest closed-owner boxes to fill gaps."""
    candidates = [*ordinary, *excluded]
    if not excluded or len(candidates) < 4:
        return None, 'insufficient_evidence'
    if len(candidates) > MAX_TEMPLATE_CANDIDATES:
        return None, 'excess_template_candidates'
    if len({obj['track_id'] for obj in candidates}) != len(candidates):
        return None, 'ambiguous_track_ids'
    required_ids = set(locked_ids.values()) | {obj['track_id'] for obj in ordinary}
    old_ids = set(old_ids)
    best_old_count = None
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
        old_count = sum(tid in old_ids for tid in ids)
        if best_old_count is None or old_count < best_old_count:
            best_old_count = old_count
            solutions.clear()
        if old_count == best_old_count:
            solutions[tuple(obj['track_id'] for obj in ordered)] = ordered
    if len(solutions) > 1:
        return None, 'ambiguous_template_match'
    return (next(iter(solutions.values())), 'matched') if solutions else (None, 'no_template_match')
