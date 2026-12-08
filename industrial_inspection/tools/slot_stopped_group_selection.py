"""Choose a stopped carrier from real observations, independently of old ownership."""
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from industrial_inspection.tools.slot_group_tracker import valid_slot_geometry


@dataclass
class GroupSelection:
    observations: tuple  # Four S-ordered entries; one may be None.
    layout: np.ndarray
    error_px: float
    spacing: float
    error_ratio: float

    @property
    def measured(self):
        return frozenset(i for i,o in enumerate(self.observations) if o is not None)


def _fit(reference, roles, measured):
    source = reference[list(roles)]
    origin, target = source.mean(axis=0), measured.mean(axis=0)
    centered = source-origin
    u,singular,vt = np.linalg.svd(centered.T @ (measured-target))
    rotation = u @ vt
    if np.linalg.det(rotation)<=0 or np.sum(centered**2)<=1e-9:
        return None
    scale = singular.sum()/np.sum(centered**2)
    angle = abs(np.degrees(np.arctan2(rotation[0,1],rotation[0,0])))
    # Same bounds as the existing template scale/direction checks.
    if not .5<=scale<=2. or np.cos(np.radians(angle))<.8:
        return None
    return (reference-origin) @ (scale*rotation)+target


def _image_points(points, calibration):
    if calibration is None:
        return points.copy()
    homogeneous = np.column_stack((points,np.ones(len(points)))) @ np.linalg.inv(calibration.homography).T
    return homogeneous[:,:2]/homogeneous[:,2:] * calibration.image_size/calibration.calibration_size


def select_stopped_group(reference, observations, *, pose_gate, fit_ratio=.1, calibration=None,
                         operation_progress=None, entry_fraction=1.):
    """Fit three/four real points; old/new flags and existing bindings are not inputs.

    Translation, rotation and uniform scale are bounded. A fourth observation
    must also agree with the other three's independent projection.
    """
    reference = np.asarray(reference,dtype=float)
    if not valid_slot_geometry(reference):
        return None,dict(status='invalid_reference')
    spacing = float(np.min(np.linalg.norm(reference[:,None]-reference[None,:],axis=2)
                           [np.triu_indices(4,1)]))
    work_reference = reference if calibration is None else calibration.project(reference)
    work_spacing = float(np.min(np.linalg.norm(work_reference[:,None]-work_reference[None,:],axis=2)
                                [np.triu_indices(4,1)]))
    gate = max(2.,work_spacing*fit_ratio)
    observations = [o for o in observations if np.min(np.linalg.norm(
        reference-np.asarray(o['center']),axis=1))<=pose_gate+spacing*fit_ratio]
    if not 3<=len(observations)<=6:
        return None,dict(status='waiting_real_candidates',candidate_count=len(observations))
    ids = [o.get('track_id') for o in observations]
    if None in ids or len(set(ids))!=len(ids):
        return None,dict(status='ambiguous_observation_ids')
    solutions = {}
    for count in (4,3):
        for objects in combinations(observations,count):
            measured = np.asarray([o['center'] for o in objects],dtype=float)
            work_measured = measured if calibration is None else calibration.project(measured)
            for roles in permutations(range(4),count):
                work_layout = _fit(work_reference,roles,work_measured)
                if work_layout is None:
                    continue
                layout = _image_points(work_layout,calibration)
                if layout is None or max(np.linalg.norm(layout-reference,axis=1))>pose_gate:
                    continue
                progress = None if operation_progress is None else operation_progress(layout.mean(axis=0))
                if progress is not None and progress>entry_fraction:
                    continue
                error = float(max(np.linalg.norm(work_layout[list(roles)]-work_measured,axis=1)))
                if error>gate or not valid_slot_geometry(layout):
                    continue
                if count==4:
                    consistent = True
                    for missing in range(4):
                        keep = [i for i in range(4) if i!=missing]
                        independent = _fit(work_reference,[roles[i] for i in keep],work_measured[keep])
                        if independent is None or np.linalg.norm(
                                independent[roles[missing]]-work_measured[missing])>gate:
                            consistent = False
                            break
                    if not consistent:
                        continue
                ordered = [None]*4
                for role,obj in zip(roles,objects):ordered[role] = obj
                # Keep measured centers; project only the missing corner.
                image_error = float(max(np.linalg.norm(layout[list(roles)]-measured,axis=1)))
                layout[list(roles)] = measured
                if not valid_slot_geometry(layout):
                    continue
                key = tuple(None if o is None else o['track_id'] for o in ordered)
                solutions[key] = GroupSelection(tuple(ordered),layout,image_error,spacing,error/work_spacing)
    # Three-point subsets of a verified quartet are the same carrier hypothesis.
    quartets = [key for key in solutions if None not in key]
    solutions = {key:match for key,match in solutions.items() if None not in key
        or not any(all(tid is None or tid==quad[i] for i,tid in enumerate(key)) for quad in quartets)}
    ranked = sorted(solutions.values(),key=lambda match:match.error_ratio)
    if not ranked:
        return None,dict(status='no_template_group',candidate_count=len(observations))
    best = ranked[0]
    if len(ranked)>1 and ranked[1].error_ratio-best.error_ratio<fit_ratio*.2:
        return None,dict(status='ambiguous_template_groups',candidate_count=len(observations),
                         best_error_px=best.error_px,second_error_px=ranked[1].error_px)
    return best,dict(status='matched',candidate_count=len(observations),
        track_ids=[None if o is None else o['track_id'] for o in best.observations],
        measured_slot_ids=[i+1 for i in sorted(best.measured)],fit_error_px=best.error_px,
        fit_error_ratio=best.error_ratio)


class StoppedGroupReview:
    def __init__(self):
        self.layout = None
        self.measured = frozenset()
        self.since = self.at = None
        self.frames = 0
        self.diagnostic = dict(status='waiting')

    def update(self, reference, observations, now, *, pose_gate, fit_ratio,
               stable_seconds, minimum_frames, stability_ratio, calibration=None,
               operation_progress=None, entry_fraction=1.):
        match,info = select_stopped_group(reference,observations,pose_gate=pose_gate,
                                         fit_ratio=fit_ratio,calibration=calibration,
                                         operation_progress=operation_progress,entry_fraction=entry_fraction)
        self.diagnostic = info
        if match is None:
            self.layout = None
            self.frames = 0
            return None
        if (self.layout is None or now-self.at>.25 or len(self.measured & match.measured)<3
                or max(np.linalg.norm(match.layout-self.layout,axis=1))>match.spacing*stability_ratio):
            self.layout = match.layout.copy()
            self.measured = match.measured
            self.since,self.frames = now,0
        else:
            self.measured &= match.measured
        self.frames += 1
        self.at = now
        ready = self.frames>=max(3,minimum_frames) and now-self.since+1e-9>=stable_seconds
        self.diagnostic.update(status='stopped_group' if ready else 'confirming_stop',
                               stable_frames=self.frames,stable_since=self.since)
        return match if ready else None
