"""Bounds for similarity matching in one camera's slot plane."""
from dataclasses import dataclass

import numpy as np

from industrial_inspection.tools import slot_process_config as process_config


@dataclass(frozen=True)
class TemplateMatchLimits:
    maximum_center_shift_ratio: float | None = process_config.TEMPLATE_SAME_PHASE_MAX_CENTER_SHIFT_RATIO
    angle_tolerance_degrees: float = process_config.TEMPLATE_SAME_PHASE_ANGLE_TOLERANCE_DEGREES
    minimum_scale: float = process_config.TEMPLATE_SAME_PHASE_MIN_SCALE
    maximum_scale: float = process_config.TEMPLATE_SAME_PHASE_MAX_SCALE
    maximum_error_ratio: float = process_config.TEMPLATE_SAME_PHASE_MAX_ERROR_RATIO
    counterclockwise_angle_tolerance_degrees: float | None = None

    def __post_init__(self):
        values = [self.angle_tolerance_degrees, self.minimum_scale,
                  self.maximum_scale, self.maximum_error_ratio]
        shift = self.maximum_center_shift_ratio
        counterclockwise = self.counterclockwise_angle_tolerance_degrees
        if (not np.isfinite(values).all() or not 0 < self.angle_tolerance_degrees < 45
                or (counterclockwise is not None and
                    (not np.isfinite(counterclockwise) or not 0 < counterclockwise < 45))
                or not 0 < self.minimum_scale <= self.maximum_scale
                or not 0 < self.maximum_error_ratio < 1
                or (shift is not None and (not np.isfinite(shift) or shift < 0))):
            raise ValueError("Invalid slot template matching limits")

    @classmethod
    def from_config(cls, config=None, *, cross_phase=False):
        phase = "cross_phase" if cross_phase else "same_phase"
        defaults = process_config.template_matching_config()["template_matching"][phase]
        overrides = dict(config or {})
        if "angle_tolerance_degrees" in overrides and "counterclockwise_angle_tolerance_degrees" not in overrides:
            # A legacy explicit angle override remains symmetric.
            overrides["counterclockwise_angle_tolerance_degrees"] = None
        return cls(**(defaults | overrides))

    def allows_rotation(self, clockwise_degrees):
        counterclockwise = self.counterclockwise_angle_tolerance_degrees
        if counterclockwise is None:
            counterclockwise = self.angle_tolerance_degrees
        return -counterclockwise <= clockwise_degrees <= self.angle_tolerance_degrees

    def review(self, reference, fitted_layout, scale):
        """Measure layout-center motion, not the affine translation coefficient."""
        reference = np.asarray(reference, dtype=float)
        fitted_layout = np.asarray(fitted_layout, dtype=float)
        spacing = float(np.min(np.linalg.norm(reference[:, None]-reference[None, :], axis=2)
                               [np.triu_indices(4, 1)]))
        delta = fitted_layout.mean(0)-reference.mean(0)
        ratio = float(np.linalg.norm(delta)/max(spacing, 1e-9))
        info = dict(center_shift_xy=delta.tolist(), center_shift_ratio=ratio,
                    maximum_center_shift_ratio=self.maximum_center_shift_ratio,
                    minimum_scale=self.minimum_scale, maximum_scale=self.maximum_scale)
        if not np.isfinite([*delta, scale, ratio]).all() or spacing <= 1e-9:
            return False, dict(info, status="invalid_geometry")
        if not self.minimum_scale <= scale <= self.maximum_scale:
            return False, dict(info, status="scale_mismatch")
        if self.maximum_center_shift_ratio is not None and ratio > self.maximum_center_shift_ratio:
            return False, dict(info, status="center_shift_mismatch")
        return True, info
