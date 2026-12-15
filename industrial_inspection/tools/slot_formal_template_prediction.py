"""Predict missing, already numbered slots from a fixed same-group layout."""
import cv2
import numpy as np

from industrial_inspection.tools import slot_process_config as config
from industrial_inspection.tools.slot_identity_handoff import _similarity


class FormalLoadTemplatePrediction:
    def __init__(self, reference):
        self.reference = np.asarray(reference, dtype=float).copy()
        values = [config.FORMAL_LOAD_TEMPLATE_HOLD_SECONDS, config.FORMAL_LOAD_TEMPLATE_MAX_SHIFT_PX,
                  config.FORMAL_LOAD_TEMPLATE_MAX_ROTATION_DEGREES, config.FORMAL_LOAD_TEMPLATE_MIN_SCALE,
                  config.FORMAL_LOAD_TEMPLATE_MAX_SCALE, config.FORMAL_LOAD_TEMPLATE_FIT_ERROR_PX]
        if (self.reference.shape != (4, 2) or not np.isfinite(self.reference).all()
                or not np.isfinite(values).all() or min(values) < 0
                or config.FORMAL_LOAD_TEMPLATE_MIN_SCALE <= 0
                or config.FORMAL_LOAD_TEMPLATE_MAX_SCALE < config.FORMAL_LOAD_TEMPLATE_MIN_SCALE):
            raise ValueError('Invalid formal loading template or prediction limits')
        self.reference.setflags(write=False)
        self.layout = None
        self.measured_at = None
        self.prepared_at = None
        self.targets = {}
        self.diagnostic = {'status': 'waiting_for_support'}

    def update(self, observations, missing, now, *, enabled, roi=None):
        self.prepared_at, self.targets = now, {}
        if not enabled:
            self.layout = self.measured_at = None
            self.diagnostic = {'status': 'inactive'}
            return
        anchors = sorted(observations)
        if len(anchors) >= 2:
            target = np.asarray([observations[i]['center'] for i in anchors], dtype=float)
            transform = _similarity(self.reference[anchors], target,
                scale_bounds=(config.FORMAL_LOAD_TEMPLATE_MIN_SCALE, config.FORMAL_LOAD_TEMPLATE_MAX_SCALE))
            reason = 'scale_or_geometry_mismatch'
            if transform is not None:
                matrix, shift = transform
                layout = self.reference @ matrix+shift
                angle = abs(float(np.degrees(np.arctan2(matrix[0, 1], matrix[0, 0]))))
                error = float(np.max(np.linalg.norm(layout[anchors]-target, axis=1)))
                displacement = float(np.max(np.linalg.norm(layout-self.reference, axis=1)))
                valid = (np.isfinite(layout).all()
                    and angle <= config.FORMAL_LOAD_TEMPLATE_MAX_ROTATION_DEGREES
                    and displacement <= config.FORMAL_LOAD_TEMPLATE_MAX_SHIFT_PX
                    and error <= config.FORMAL_LOAD_TEMPLATE_FIT_ERROR_PX
                    and len(cv2.convexHull(layout.astype(np.float32))) == 4)
                self.diagnostic = dict(status='matched' if valid else 'motion_or_fit_mismatch',
                    support_slot_ids=[i+1 for i in anchors],
                    support_track_ids=[observations[i]['track_id'] for i in anchors],
                    angle_degrees=angle, scale=float(np.sqrt(np.linalg.det(matrix))),
                    fit_error_px=error, maximum_displacement_px=displacement)
                if valid:
                    self.layout, self.measured_at = layout, now
                else:
                    self.layout = self.measured_at = None
                    return
            else:
                self.layout = self.measured_at = None
                self.diagnostic = {'status': reason, 'support_slot_ids': [i+1 for i in anchors]}
                return
        elif self.layout is None or now-self.measured_at > config.FORMAL_LOAD_TEMPLATE_HOLD_SECONDS:
            self.diagnostic = {'status': 'insufficient_fresh_support', 'support_slot_ids': [i+1 for i in anchors]}
            return
        else:
            self.diagnostic = dict(self.diagnostic, status='held_template_prediction')
        for index in missing:
            point = self.layout[index]
            if roi is None or cv2.pointPolygonTest(roi, tuple(point), False) >= 0:
                self.targets[index] = point.copy()
        self.diagnostic.update(measured_at=self.measured_at, age_seconds=now-self.measured_at,
            predicted_slot_ids=[i+1 for i in sorted(self.targets)],
            centers_xy={str(i+1): point.tolist() for i, point in self.targets.items()})
