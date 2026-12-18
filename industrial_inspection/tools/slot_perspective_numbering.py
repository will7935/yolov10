"""Preserve physical slot numbers across a calibrated unload-to-load rotation."""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import cv2
import numpy as np

from industrial_inspection.tools.slot_template_limits import TemplateMatchLimits
from industrial_inspection.tools.slot_process_config import template_matching_config


class SlotPerspectiveNumbering:
    def __init__(self, config, image_size, *, matching_config=None):
        settings = template_matching_config() | (matching_config or {})
        # Legacy algorithm keys in calibration files must not override process settings.
        self.config = {key: value for key, value in config.items() if key not in settings} | settings
        self.image_size = np.asarray(image_size, dtype=float)
        self.calibration_size = np.asarray(config["image_size"], dtype=float)
        self.homography = np.asarray(config["homography"], dtype=float)
        self.rotation_degrees = float(config["unload_to_load_clockwise_degrees"])
        self.angle_tolerance = float(settings["angle_tolerance_degrees"])
        self.maximum_error_ratio = float(settings["maximum_error_ratio"])
        matching = settings["template_matching"]
        self.same_phase_limits = TemplateMatchLimits.from_config(matching.get("same_phase"))
        self.cross_phase_limits = TemplateMatchLimits.from_config(matching.get("cross_phase"), cross_phase=True)
        self.triplet_maximum_error_ratio = float(matching.get("triplet_maximum_error_ratio",
            template_matching_config()["template_matching"]["triplet_maximum_error_ratio"]))
        if not np.isfinite(self.triplet_maximum_error_ratio) or not 0 < self.triplet_maximum_error_ratio < 1:
            raise ValueError("Invalid triplet template error ratio")
        same_pose = settings["same_pose_mode"]
        self.same_pose_enabled = bool(same_pose["enabled"])
        self.same_pose_tolerance = float(same_pose["angle_tolerance_degrees"])
        self.same_pose_maximum_error = float(same_pose["maximum_error_ratio"])
        self.rotation_mode = None
        self.rotation_mode_diagnostic = {"status": "waiting_for_measured_quartet"}
        self._rotation_review = None
        if (self.image_size.shape != (2,) or self.calibration_size.shape != (2,)
                or not np.isfinite([*self.image_size, *self.calibration_size]).all()
                or min(*self.image_size, *self.calibration_size) <= 0
                or self.homography.shape != (3, 3) or not np.isfinite(self.homography).all()
                or abs(np.linalg.det(self.homography)) < 1e-12
                or not np.isfinite([self.rotation_degrees, self.angle_tolerance,
                                    self.maximum_error_ratio, self.same_pose_tolerance,
                                    self.same_pose_maximum_error]).all()
                or not 0 < self.angle_tolerance < 45 or not 0 < self.maximum_error_ratio < 1
                or not 0 < self.same_pose_tolerance <= 10
                or not 0 < self.same_pose_maximum_error <= self.maximum_error_ratio):
            raise ValueError("Invalid slot perspective numbering calibration")

    @classmethod
    def for_source(cls, filename, source, image_size, *, matching_config=None):
        """Apply the configured camera-plane calibration to every input video."""
        if not filename or source is None:
            return None
        with Path(filename).open(encoding="utf-8") as stream:
            config = json.load(stream)
        return cls(config, image_size, matching_config=matching_config)

    def project(self, points):
        points = np.asarray(points, dtype=float)*self.calibration_size/self.image_size
        homogeneous = np.column_stack((points, np.ones(len(points)))) @ self.homography.T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-9):
            raise ValueError("Slot position lies outside the calibrated perspective plane")
        return homogeneous[:, :2]/homogeneous[:, 2:]

    def unproject(self, points):
        """Return calibrated plane coordinates to the current camera image."""
        points = np.asarray(points, dtype=float)
        homogeneous = np.column_stack((points, np.ones(len(points)))) @ np.linalg.inv(self.homography).T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-9):
            raise ValueError("Slot position crosses the calibrated plane horizon")
        return homogeneous[:, :2]/homogeneous[:, 2:]*self.image_size/self.calibration_size

    @staticmethod
    def fit_rotation(reference, current):
        x = reference-reference.mean(axis=0)
        y = current-current.mean(axis=0)
        u, singular, vh = np.linalg.svd(x.T @ y)
        signs = np.array([1., np.linalg.det(u @ vh)])
        rotation = (u*signs) @ vh
        scale = float(np.sum(singular*signs)/np.sum(x*x))
        residual = float(np.sqrt(np.mean(np.sum((x @ rotation*scale-y)**2, axis=1))))
        angle = float(np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0])))
        return angle, scale, residual

    def rotate_about_machine(self, reference, machine_center, clockwise_degrees):
        """Carry physical S1-S4 through a pure rotation in the calibrated plane."""
        points = self.project(reference)
        pivot, = self.project([machine_center])
        angle = np.radians(clockwise_degrees)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        predicted = (points-pivot) @ rotation.T+pivot
        homogeneous = np.column_stack((predicted, np.ones(len(points)))) @ np.linalg.inv(self.homography).T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-9):
            raise ValueError("Orbit prediction crosses the calibrated plane horizon")
        return homogeneous[:, :2]/homogeneous[:, 2:]*self.image_size/self.calibration_size

    def _rotation_parameters(self, same_load_pose=False):
        if same_load_pose:
            return (0., self.same_phase_limits.angle_tolerance_degrees,
                    self.same_phase_limits.maximum_error_ratio)
        if not same_load_pose and self.rotation_mode == "same_pose":
            return 0., self.same_pose_tolerance, self.same_pose_maximum_error
        return (0. if same_load_pose else self.rotation_degrees,
                self.angle_tolerance, self.maximum_error_ratio)

    def lock_calibrated_mode(self, now):
        """An existing two/three-point formal mapping commits the original mode."""
        if self.rotation_mode is None:
            self.rotation_mode = "calibrated"
            self._rotation_review = None
            self.rotation_mode_diagnostic = {"status": "locked", "mode": "calibrated",
                "expected_clockwise_degrees": self.rotation_degrees, "locked_at": float(now),
                "source": "validated_formal_numbering"}

    def review_rotation_modes(self, reference, current, track_ids, now, *,
                              stable_seconds, minimum_frames, stability_ratio):
        """Only G1's admitted, unoccluded real quartet may select the extra mode."""
        if not self.same_pose_enabled or self.rotation_mode is not None:
            return dict(self.rotation_mode_diagnostic)
        if current is None:
            self._rotation_review = None
            if self.rotation_mode_diagnostic.get("status") != "ambiguous":
                self.rotation_mode_diagnostic = {"status": "waiting_for_measured_quartet"}
            return dict(self.rotation_mode_diagnostic)
        choices = []
        for mode, expected, tolerance, maximum_error in (
                ("calibrated", self.rotation_degrees, self.angle_tolerance, self.maximum_error_ratio),
                ("same_pose", 0., self.same_pose_tolerance, self.same_pose_maximum_error)):
            order, info = self._match(reference, current, expected=expected,
                angle_tolerance=tolerance, maximum_error=maximum_error)
            choices.append({**info, "mode": mode,
                            "slot_track_ids": None if order is None else
                                [int(track_ids[i]) for i in order]})
        accepted = [item for item in choices if item["status"] == "matched"]
        info = {"status": "no_compatible_mode", "candidates": choices}
        if len(accepted) == 2:
            if accepted[0]["slot_track_ids"] == accepted[1]["slot_track_ids"]:
                accepted = accepted[:1]  # Preserve the original rule when roles agree.
            else:
                accepted.sort(key=lambda item: item["error_ratio"])
                accepted = accepted[:1] if accepted[1]["error_ratio"]-accepted[0]["error_ratio"] >= .05 else []
                info["status"] = "ambiguous"
        if len(accepted) != 1:
            self._rotation_review = None
            self.rotation_mode_diagnostic = info
            return dict(info)
        chosen, points = accepted[0], np.asarray(current, dtype=float)
        key = (chosen["mode"], tuple(chosen["slot_track_ids"]), tuple(track_ids))
        spacing = float(np.min(np.linalg.norm(points[:, None]-points[None, :], axis=2)
                               [np.triu_indices(4, 1)]))
        review = self._rotation_review
        if (review is None or review["key"] != key
                or now-review["last_seen"] > max(.25, stable_seconds)
                or np.max(np.linalg.norm(points-review["points"], axis=1)) > spacing*stability_ratio):
            review = {"key": key, "points": points.copy(), "since": now, "frames": 0}
        review.update(last_seen=now, frames=review["frames"]+1)
        self._rotation_review = review
        info.update(status="confirming", mode=chosen["mode"], stable_frames=review["frames"],
                    stable_since=review["since"])
        if review["frames"] >= max(2, minimum_frames) and now-review["since"]+1e-9 >= stable_seconds:
            self.rotation_mode = chosen["mode"]
            info.update(status="locked", locked_at=float(now), source="stable_measured_g1_quartet",
                        expected_clockwise_degrees=(0. if self.rotation_mode == "same_pose" else self.rotation_degrees))
            self._rotation_review = None
        self.rotation_mode_diagnostic = info
        return dict(info)

    def _rotation_wait_reason(self):
        if self.rotation_mode_diagnostic.get("status") == "ambiguous":
            return "ambiguous_rotation_mode"
        if (self.rotation_mode is None and self.rotation_mode_diagnostic.get("status") == "confirming"
                and self.rotation_mode_diagnostic.get("mode") == "same_pose"):
            return "confirming_rotation_mode"
        return None

    def match(self, reference, current, *, inferred_indices=(), same_load_pose=False, establish_pose=False):
        expected, tolerance, maximum_error = self._rotation_parameters(same_load_pose)
        if not same_load_pose and (waiting := self._rotation_wait_reason()):
            return None, {"status": waiting, "rotation_mode": dict(self.rotation_mode_diagnostic)}
        order, info = self._match(reference, current, inferred_indices=inferred_indices,
            same_load_pose=same_load_pose, expected=expected,
            angle_tolerance=tolerance, maximum_error=maximum_error, establish_pose=establish_pose)
        return order, dict(info, rotation_mode=dict(self.rotation_mode_diagnostic))

    def _match(self, reference, current, *, expected, angle_tolerance, maximum_error,
               inferred_indices=(), same_load_pose=False, establish_pose=False):
        diagnostic = {"status": "waiting_for_reference", "expected_clockwise_degrees": expected,
                      "reference": "g1_load" if same_load_pose else "same_group_unload"}
        if reference is None:
            return None, diagnostic
        if np.shape(reference) != (4, 2) or np.shape(current) != (4, 2):
            return None, dict(diagnostic, status="invalid_geometry")
        try:
            reference, current = self.project(reference), self.project(current)
        except ValueError:
            return None, dict(diagnostic, status="invalid_projection")
        offsets = [points-points.mean(axis=0) for points in (reference, current)]
        rings = [np.argsort(np.arctan2(delta[:, 1], delta[:, 0])) for delta in offsets]
        if any(not cv2.isContourConvex(points[ring].astype(np.float32))
               for points, ring in zip((reference, current), rings)):
            return None, dict(diagnostic, status="invalid_geometry")
        spacing = float(np.min(np.linalg.norm(reference[:, None]-reference[None, :], axis=2)
                               [np.triu_indices(4, 1)]))
        if spacing < 1e-6:
            return None, dict(diagnostic, status="invalid_geometry")
        inferred = set(inferred_indices)
        limits = self.same_phase_limits if same_load_pose else self.cross_phase_limits
        alternatives = []
        for shift in range(4):
            order = np.empty(4, dtype=int)
            order[rings[0]] = np.roll(rings[1], shift)
            measured = [i for i in range(4) if order[i] not in inferred]
            if len(measured) < 3:
                return None, dict(diagnostic, status="insufficient_measured_support")
            angle, scale, residual = self.fit_rotation(reference[measured], current[order[measured]])
            angle_error = abs((angle-expected+180) % 360-180)
            error_ratio = residual/(spacing*max(scale, 1e-9))
            radians = np.radians(angle)
            rotation = np.array([[np.cos(radians), np.sin(radians)],
                                 [-np.sin(radians), np.cos(radians)]])
            fitted = ((reference-reference[measured].mean(0)) @ rotation*scale
                      + current[order[measured]].mean(0))
            allowed, bounds = limits.review(reference, fitted, scale)
            if establish_pose and not inferred:
                # A stable real quartet anchors a new group's position. Later
                # movement gates stay relative to that group, not G1's center.
                global_bounds = bounds
                allowed, bounds = limits.review(reference+fitted.mean(0)-reference.mean(0), fitted, scale)
                bounds.update(pose_anchor='current_real_quartet',
                    global_center_shift_ratio=global_bounds['center_shift_ratio'])
            alternatives.append((angle_error, order, dict(diagnostic,
                **bounds, transform_allowed=allowed,
                clockwise_degrees=angle, angle_error_degrees=angle_error, scale=scale,
                error_ratio=error_ratio, measured_support=len(measured))))
        angle_error, order, diagnostic = min(alternatives, key=lambda item: item[0])
        if angle_error > angle_tolerance:
            return None, dict(diagnostic, status="rotation_mismatch")
        if not diagnostic["transform_allowed"]:
            return None, diagnostic
        if diagnostic["error_ratio"] > maximum_error:
            return None, dict(diagnostic, status="layout_mismatch")
        return order, dict(diagnostic, status="matched", point_indices_in_slot_order=order.tolist())

    def align_load_layout(self, reference, current, anchor_indices):
        """Express a later measured layout in the original loading pose."""
        anchors = list(anchor_indices)
        if len(anchors) < 2:
            return None, {"status": "insufficient_measured_support"}
        try:
            reference, current = self.project(reference), self.project(current)
        except ValueError:
            return None, {"status": "invalid_projection"}
        spacing = float(np.min(np.linalg.norm(reference[anchors, None]-reference[None, anchors], axis=2)
                               [np.triu_indices(len(anchors), 1)]))
        if spacing < 1e-6:
            return None, {"status": "invalid_geometry"}
        angle, scale, residual = self.fit_rotation(reference[anchors], current[anchors])
        error = residual/(spacing*max(scale, 1e-9))
        info = {"status": "aligned", "clockwise_degrees": angle, "scale": scale,
                "error_ratio": error, "measured_support": len(anchors)}
        if (not self.same_phase_limits.minimum_scale <= scale <= self.same_phase_limits.maximum_scale
                or error > self.same_phase_limits.maximum_error_ratio):
            return None, dict(info, status="layout_mismatch")
        radians = np.radians(angle)
        rotation = np.array([[np.cos(radians), np.sin(radians)],
                             [-np.sin(radians), np.cos(radians)]])
        aligned = ((current-current[anchors].mean(0)) @ rotation.T/scale
                   + reference[anchors].mean(0))
        homogeneous = np.column_stack((aligned, np.ones(4))) @ np.linalg.inv(self.homography).T
        if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-9):
            return None, dict(info, status="invalid_projection")
        return homogeneous[:, :2]/homogeneous[:, 2:]*self.image_size/self.calibration_size, info

    def missing_load_point(self, reference, observed, roi, *, same_load_pose=True,
                           preferred_slot_ids=None, reference_is_reliable=True):
        if reference is not None and reference_is_reliable:
            return self._project_missing_template_point(reference, observed, roi,
                same_load_pose=same_load_pose, preferred_slot_ids=preferred_slot_ids)
        return self._parallelogram_load_point(reference, observed, roi,
            same_load_pose=same_load_pose, preferred_slot_ids=preferred_slot_ids)

    def _project_missing_template_point(self, reference, observed, roi, *, same_load_pose,
                                        preferred_slot_ids=None, known_slot_ids=None):
        """Fit only measured anchors, then project the template's missing role."""
        from industrial_inspection.tools.slot_group_tracker import valid_slot_geometry

        expected, tolerance, maximum_error = self._rotation_parameters(same_load_pose)
        info = dict(reference='g1_load' if same_load_pose else 'same_group_unload',
            expected_clockwise_degrees=expected, measured_support=3, prediction_source='template_projection')
        if not same_load_pose and (waiting := self._rotation_wait_reason()):
            return None, dict(info, status=waiting)
        try:
            source, measured = self.project(reference), self.project(observed)
        except (ValueError, TypeError):
            return None, dict(info, status='invalid_projection')
        if source.shape != (4, 2) or measured.shape != (3, 2):
            return None, dict(info, status='invalid_geometry')
        spacing = float(np.min(np.linalg.norm(source[:, None]-source[None, :], axis=2)[np.triu_indices(4,1)]))
        if spacing < 1e-6 or abs(np.cross(measured[1]-measured[0], measured[2]-measured[0])) < 1e-6:
            return None, dict(info, status='invalid_geometry')
        limits = self.same_phase_limits if same_load_pose else self.cross_phase_limits
        alternatives = []
        assignments = (itertools.permutations(range(4), 3) if known_slot_ids is None
                       else [tuple(slot_id-1 for slot_id in known_slot_ids)])
        for roles in assignments:
            anchors = source[list(roles)]
            if np.cross(anchors[1]-anchors[0], anchors[2]-anchors[0])*np.cross(
                    measured[1]-measured[0], measured[2]-measured[0]) <= 0:
                continue
            angle, scale, residual = self.fit_rotation(anchors, measured)
            radians = np.radians(angle)
            rotation = np.array([[np.cos(radians),np.sin(radians)],[-np.sin(radians),np.cos(radians)]])
            fitted = (source-anchors.mean(0)) @ rotation*scale+measured.mean(0)
            error = residual/(spacing*max(scale,1e-9))
            angle_error = abs((angle-expected+180)%360-180)
            allowed, bounds = limits.review(source, fitted, scale)
            missing, = set(range(4))-set(roles)
            try:
                point = self.unproject(fitted[[missing]])[0]
            except ValueError:
                continue
            status = ('rotation_mismatch' if angle_error > tolerance else
                bounds.get('status','center_shift_mismatch') if not allowed else
                'layout_mismatch' if error > maximum_error else
                'invalid_geometry' if not valid_slot_geometry(np.vstack((observed, point))) else
                'outside_roi' if roi is not None and cv2.pointPolygonTest(roi,tuple(point),False)<0 else 'matched')
            item = info | bounds | dict(status=status, slot_ids_in_observation_order=[i+1 for i in roles],
                missing_slot_id=missing+1, center_xy=point.tolist(), clockwise_degrees=angle,
                angle_error_degrees=angle_error, scale=scale, error_ratio=error)
            alternatives.append((error, item))
        alternatives.sort(key=lambda entry: entry[0])
        info['candidates'] = [item for _,item in alternatives]
        if not alternatives:
            return None, dict(info,status='invalid_geometry')
        # Apply the same admission gates and ambiguity check as the original
        # three-point path. Ineligible rotations cannot compete with valid roles.
        accepted = [item for _, item in alternatives if item['status'] == 'matched']
        if not accepted:
            return None, dict(info,status='no_compatible_corner',best_candidate=alternatives[0][1])
        near = [item for item in accepted if item['error_ratio']-accepted[0]['error_ratio'] < .05]
        best = near[0]
        selection = 'lowest_measured_error'
        if len(near)>1:
            preferred = [item for item in near if item['status']=='matched'
                         and item['slot_ids_in_observation_order']==preferred_slot_ids]
            if len(preferred)!=1:
                return None,dict(info,status='ambiguous_corner',candidate_count=len(near))
            best,selection = preferred[0],'previous_verified_roles'
        return np.asarray(best['center_xy']), info | best | dict(
            status='matched', selection=selection, candidate_count=len(near))

    def _parallelogram_load_point(self, reference, observed, roi, *, same_load_pose=True,
                                 preferred_slot_ids=None):
        """Select a corner from measured support and the reference phase's rotation."""
        from industrial_inspection.tools.slot_group_tracker import infer_fourth_parallelogram_candidates

        info = {"status": "waiting_for_reference",
                "reference": "g1_load" if same_load_pose else "same_group_unload",
                "expected_clockwise_degrees": self._rotation_parameters(same_load_pose)[0],
                "measured_support": 3}
        if reference is None:
            return None, info
        observed = np.asarray(observed, dtype=float)
        accepted, reviewed = [], []
        for point in infer_fourth_parallelogram_candidates(observed):
            if roi is not None and cv2.pointPolygonTest(roi, tuple(point), False) < 0:
                reviewed.append({"center_xy": point.tolist(), "status": "outside_roi"})
                continue
            order, match = self.match(reference, np.vstack((observed, point)),
                                     inferred_indices=(3,), same_load_pose=same_load_pose)
            reviewed.append({**match, "center_xy": point.tolist()})
            if order is not None:
                # Rotation is an admission gate in match(), not a competing score:
                # a smaller angle must not outweigh a better measured triangle.
                score = match["error_ratio"]
                accepted.append((score, point, order, match))
        info["candidates"] = reviewed
        if not accepted:
            return None, dict(info, status="no_compatible_corner")
        accepted.sort(key=lambda item: (item[0], item[3]["angle_error_degrees"]))
        chosen = accepted[0]
        selection = "lowest_shape_error"
        if len(accepted) > 1 and accepted[1][0]-accepted[0][0] < .05:
            compatible = [item for item in accepted if item[0]-accepted[0][0] < .05
                          and preferred_slot_ids is not None
                          and (np.argsort(item[2])+1)[:3].tolist() == list(preferred_slot_ids)]
            if len(compatible) != 1:
                return None, dict(info, status="ambiguous_corner", candidate_count=len(accepted))
            chosen, selection = compatible[0], "previous_verified_roles"
        _, point, order, match = chosen
        roles = np.argsort(order)+1
        return point, dict(info, status="matched", candidate_count=len(accepted),
            slot_ids_in_observation_order=roles[:3].tolist(), missing_slot_id=int(roles[3]),
            center_xy=point.tolist(), clockwise_degrees=match["clockwise_degrees"],
            error_ratio=match["error_ratio"], scale=match["scale"], selection=selection)

    def snapshot(self):
        return {**self.config, "runtime_image_size": self.image_size.tolist(),
                "rotation_mode": dict(self.rotation_mode_diagnostic)}

    def match_pair(self, reference, layout, direction, roi, *, same_load_pose=False):
        """Fit two measured centers; use the preview only to reject incompatible geometry."""
        expected, tolerance, maximum_error = self._rotation_parameters(same_load_pose)
        info = {"status": "waiting_for_reference", "measured_support": 2,
                "reference": "g1_load" if same_load_pose else "same_group_unload",
                "expected_clockwise_degrees": expected}
        if reference is None:
            return None, info
        if not same_load_pose and (waiting := self._rotation_wait_reason()):
            return None, dict(info, status=waiting)
        try:
            source, current = self.project(reference), self.project(layout)
        except (ValueError, TypeError):
            return None, dict(info, status="invalid_projection")
        if source.shape != (4, 2) or current.shape != (4, 2):
            return None, dict(info, status="invalid_geometry")
        rings = [np.argsort(np.arctan2((p-p.mean(0))[:, 1], (p-p.mean(0))[:, 0]))
                 for p in (source, current)]
        if any(not cv2.isContourConvex(p[ring].astype(np.float32))
               for p, ring in zip((source, current), rings)):
            return None, dict(info, status="invalid_geometry")
        spacing = float(np.min(np.linalg.norm(source[:, None]-source[None, :], axis=2)
                               [np.triu_indices(4, 1)]))
        if spacing < 1e-6 or np.linalg.norm(current[0]-current[1]) < 1e-6:
            return None, dict(info, status="invalid_geometry")
        edge = np.asarray(layout[1])-layout[0]
        normal = np.array([-edge[1], edge[0]])
        normal *= np.sign(normal @ direction)
        limits = self.same_phase_limits if same_load_pose else self.cross_phase_limits
        accepted, rejected = [], {"angle": 0, "scale": 0, "center": 0, "side": 0, "roi": 0, "geometry": 0}
        for shift in range(4):
            order = np.empty(4, dtype=int)
            order[rings[0]] = np.roll(rings[1], shift)
            roles = np.argsort(order)
            measured = source[roles[:2]]
            angle, scale, _ = self.fit_rotation(measured, current[:2])
            error = abs((angle-expected+180) % 360-180)
            if error > tolerance:
                rejected["angle"] += 1
                continue
            if not limits.minimum_scale <= scale <= limits.maximum_scale:
                rejected["scale"] += 1
                continue
            radians = np.radians(angle)
            rotation = np.array([[np.cos(radians), np.sin(radians)],
                                 [-np.sin(radians), np.cos(radians)]])
            projected = (source-measured.mean(0)) @ rotation*scale+current[:2].mean(0)
            allowed, bounds = limits.review(source, projected, scale)
            if not allowed:
                rejected["center"] += 1
                continue
            homogeneous = np.column_stack((projected, np.ones(4))) @ np.linalg.inv(self.homography).T
            if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
                rejected["geometry"] += 1
                continue
            pixels = homogeneous[:, :2]/homogeneous[:, 2:]*self.image_size/self.calibration_size
            if np.any((pixels[roles[2:]]-layout[0]) @ normal <= 0):
                rejected["side"] += 1
                continue
            if any(cv2.pointPolygonTest(roi, tuple(point), False) < 0 for point in pixels[roles[2:]]):
                rejected["roi"] += 1
                continue
            preview_error = float(np.sqrt(np.mean(np.sum(
                (projected[roles[2:]]-current[2:])**2, axis=1)))/(spacing*scale))
            if preview_error > maximum_error:
                rejected["geometry"] += 1
                continue
            accepted.append((tuple(int(i) for i in roles), dict(info,
                **bounds,
                clockwise_degrees=angle, angle_error_degrees=error, scale=scale,
                preview_error_ratio=preview_error)))
        info = dict(info, candidate_count=len(accepted), rejected_candidates=rejected)
        if len(accepted) != 1:
            return None, dict(info, status="ambiguous" if accepted else "no_compatible_pair")
        roles, measured_info = accepted[0]
        return roles, dict(measured_info, status="matched", candidate_count=1,
                           rejected_candidates=rejected, slot_ids_in_preview_order=[i+1 for i in roles])
