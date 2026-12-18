"""Validate loading observations against a trusted physical slot layout."""
from copy import deepcopy

import numpy as np

from industrial_inspection.tools.slot_identity_handoff import _similarity


class LoadPositionReview:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float).copy()
        self.pending = None
        self.suspect = False
        self.diagnostic = {'status': 'ready'}

    def _fit_motion(self, tracker, candidates, matches, hands, gate):
        rows = [i for i, j in matches.items() if not candidates[j]['conflict']
                and candidates[j].get('detection_source') != 'local_crop'
                and not tracker._occluded(candidates[j], hands)]
        if len(rows) < 2:
            return None
        target = np.asarray([candidates[matches[i]]['center'] for i in rows])
        if len(rows) == 2:
            delta = target-self.points[rows]
            lengths = np.linalg.norm(delta, axis=1)
            # A pair may advance a real turn, but not explain a lone ID jump.
            if (min(lengths) < gate*.2 or max(lengths) > min(lengths)*3
                    or np.dot(delta[0], delta[1]) < .8*np.prod(lengths)):
                return None
        calibration = tracker._load_perspective_numbering
        source = self.points if calibration is None else calibration.project(self.points)
        measured = target if calibration is None else calibration.project(target)
        transform = _similarity(source[rows], measured, scale_bounds=(.85, 1.15))
        if transform is None:
            return None
        matrix, shift = transform
        if len(rows) == 2 and abs(np.degrees(np.arctan2(matrix[0, 1], matrix[0, 0]))) > 15:
            return None
        layout = source @ matrix+shift
        if calibration is not None:
            layout = calibration.unproject(layout)
        if np.max(np.linalg.norm(layout[rows]-target, axis=1)) > max(2., gate*.2):
            return None
        return layout

    def _quartet(self, tracker, candidates, hands, gate, contour):
        identity = (tracker.phase, tracker.group_id)
        real = [j for j, obj in enumerate(candidates) if obj.get('track_id') is not None
                and not obj['conflict'] and obj.get('detection_source') != 'local_crop'
                and not tracker._occluded(obj, hands)]
        if len(real) != 4 or len({candidates[j]['track_id'] for j in real}) != 4:
            return None
        if tracker.track_store is not None and any(
                tracker.track_store.owner(candidates[j]['track_id']) not in (None, identity) for j in real):
            return None
        points = np.asarray([candidates[j]['center'] for j in real])
        if contour is not None:
            import cv2
            if any(cv2.pointPolygonTest(contour, tuple(point), False) < 0 for point in points):
                return None
        calibration = tracker._load_perspective_numbering
        if calibration is not None:
            order, info = calibration.match(self.points, points, same_load_pose=True)
            if order is None or info['error_ratio'] > tracker.initialization_stability_ratio:
                return None
        else:
            matched = tracker._match_layout_order(self.points, points, minimum_score=.8, minimum_gap=.2)
            if matched is None:
                return None
            order = matched[0]
        ordered = [real[int(j)] for j in order]
        distances = np.linalg.norm(self.points[:, None]-points[None, :], axis=2)
        for row, col in enumerate(order):
            if (distances[row, col] > gate
                    or np.min(np.delete(distances[:, col], row))-distances[row, col] < max(2., gate*tracker.ambiguity_ratio)):
                return None
        return ordered

    @staticmethod
    def _bind(tracker, candidates, ordered, now):
        old_ids = list(tracker.byte_track_ids)
        new_ids = [candidates[j]['track_id'] for j in ordered]
        store = tracker.track_store
        if store is not None:
            identity = (tracker.phase, tracker.group_id)
            logical = [store.tracks.get(tid, {}).get('logical_track_id', tid) for tid in old_ids]
            for row, tid in enumerate(new_ids):
                record = store.tracks.get(tid)
                if record is not None and record['owner'] == identity and record['slot_id'] not in (None, row+1):
                    store.split_reused_id(tid, deepcopy(record), row+1, now, now,
                                          method='load_template_position_rebind')
            for row, tid in enumerate(new_ids):
                store.bind(tid, identity, row+1)
                if tid != old_ids[row] and tid in store.tracks:
                    store.tracks[tid].update(logical_track_id=logical[row] or tid,
                        reidentified_from_track_id=old_ids[row], reid_gap_seconds=None,
                        reid_method='load_template_position_rebind')
                    store.aliases[tid] = logical[row] or tid
                    store.reidentification_events.append(dict(track_id=tid, slot_id=row+1,
                        group_id=tracker.group_id, phase=tracker.phase, at=now,
                        method='load_template_position_rebind', reidentified_from_track_id=old_ids[row]))
        tracker.byte_track_ids[:] = new_ids

    def review(self, tracker, candidates, matches, hands, now, gate, contour):
        if tracker.initialization['inferred_slot_ids']:
            return self._review_inferred_quartet(tracker, candidates, matches, hands, now, gate, contour)
        layout = self._fit_motion(tracker, candidates, matches, hands, gate)
        if layout is not None:
            self.points = layout
        distances = np.linalg.norm(self.points[:, None]-np.asarray(
            [obj['center'] for obj in candidates]).reshape((-1, 2))[None, :], axis=2)
        rejected = {i: j for i, j in matches.items() if distances[i, j] > gate
                    or np.min(np.delete(distances[:, j], i))-distances[i, j] < max(2., gate*tracker.ambiguity_ratio)}
        self.suspect |= any(candidates[j].get('track_id') == tracker.byte_track_ids[i]
            and distances[i, j] > gate
            and np.min(np.delete(distances[:, j], i)) < gate*.5 for i, j in rejected.items())
        accepted = {i: j for i, j in matches.items() if i not in rejected}
        self.diagnostic = dict(status='position_rejected' if rejected else 'accepted',
            rejected=[dict(slot_id=i+1, track_id=candidates[j].get('track_id')) for i, j in rejected.items()],
            reference_centers_xy=self.points.tolist())
        proposal = None if not self.suspect or tracker.freeze_completed_load_bindings() else self._quartet(
            tracker, candidates, hands, gate, contour)
        previous, self.pending = self.pending, None
        if proposal is None:
            return accepted
        ids = tuple(candidates[j]['track_id'] for j in proposal)
        if ids == tuple(tracker.byte_track_ids):
            self.suspect = False
            return accepted
        if not any(tid == tracker.byte_track_ids[i] for i, tid in enumerate(ids)):
            self.diagnostic['status'] = 'waiting_for_same_group_anchor'
            return accepted
        measured = np.asarray([candidates[j]['center'] for j in proposal])
        count = (previous['count']+1 if previous is not None and previous['ids'] == ids
                 and 0 < now-previous['at'] <= .25
                 and np.max(np.linalg.norm(measured-previous['points'], axis=1)) <= gate*.25 else 1)
        self.pending = dict(ids=ids, at=now, points=measured, count=count)
        self.diagnostic.update(status='confirming_rebind', track_ids_in_slot_order=list(ids), stable_frames=count)
        if count < 2:
            return accepted
        self._bind(tracker, candidates, proposal, now)
        self.pending = None
        self.suspect = False
        self.diagnostic['status'] = 'rebound'
        return dict(enumerate(proposal))

    def _review_inferred_quartet(self, tracker, candidates, matches, hands, now, gate, contour):
        """Replace a three-point hypothesis using the same three real identities."""
        from industrial_inspection.tools.slot_group_tracker import SlotState, slot_layout_error
        import cv2

        previous,self.pending = self.pending,None
        self.diagnostic = dict(status='waiting_for_real_quartet', source='inferred_quartet_template_review')
        calibration = tracker._load_perspective_numbering
        subsequent = tracker.group_id > 1
        reference = tracker._g1_load_numbering_reference if subsequent else tracker._load_numbering_reference
        weak = (tracker._g1_load_reference_inferred_slot_ids if subsequent else
                tracker.initialization.get('unload_reference', {}).get('inferred_slot_ids', []))
        old_ids = list(tracker.byte_track_ids)
        known = set(old_ids)-{None}
        real = [j for j,obj in enumerate(candidates) if obj.get('track_id') is not None
                and not obj['conflict'] and obj.get('detection_source') != 'local_crop'
                and not tracker._occluded(obj,hands)]
        if (calibration is None or reference is None or weak
                or len(tracker.initialization['inferred_slot_ids']) != 1
                or len(real)!=4 or len({candidates[j]['track_id'] for j in real})!=4
                or not known.issubset({candidates[j]['track_id'] for j in real}) or len(known)<3):
            return matches
        identity = (tracker.phase,tracker.group_id)
        if tracker.track_store is not None and any(
                tracker.track_store.owner(candidates[j]['track_id']) not in (None,identity) for j in real):
            return matches
        points = np.asarray([candidates[j]['center'] for j in real])
        if slot_layout_error(points) is None or (contour is not None and any(
                cv2.pointPolygonTest(contour,tuple(point),False)<0 for point in points)):
            return matches
        order,info = calibration.match(reference,points,same_load_pose=subsequent,establish_pose=True)
        self.diagnostic['template_match'] = info
        if order is None:
            self.diagnostic['status'] = 'quartet_template_mismatch'
            return matches
        ordered = [real[int(j)] for j in order]
        ids = [candidates[j]['track_id'] for j in ordered]
        if ids == old_ids:
            self.diagnostic['status'] = 'real_quartet_consistent'
            return matches
        measured = np.asarray([candidates[j]['center'] for j in ordered])
        count = (previous['count']+1 if previous is not None and previous['ids']==tuple(ids)
            and 0<now-previous['at']<=.25
            and np.max(np.linalg.norm(measured-previous['points'],axis=1))<=gate*.25 else 1)
        self.pending = dict(ids=tuple(ids),at=now,points=measured,count=count)
        self.diagnostic.update(status='confirming_inferred_quartet',stable_frames=count,
                               track_ids_in_slot_order=ids)
        if count<2:
            return matches
        old_slots = {tid: tracker.slots[i] for i,tid in enumerate(old_ids) if tid is not None}
        remap = {i+1: ids.index(tid)+1 for i,tid in enumerate(old_ids) if tid in ids}
        unchanged = all(old==new for old,new in remap.items())
        inferred = tracker.initialization['inferred_slot_ids'][0]
        old_prediction = tracker.slots[inferred-1]
        new_slots = [old_slots.get(tid) or (old_prediction if unchanged else SlotState(i+1))
                     for i,tid in enumerate(ids)]
        discarded = 0
        events = []
        for event in tracker.events:
            tid = event.get('byte_track_id')
            if tid in ids:
                event['slot_id'] = ids.index(tid)+1
            elif event['slot_id'] in remap:
                event['slot_id'] = remap[event['slot_id']]
            elif not unchanged:
                discarded += 1
                continue
            events.append(event)
        tracker.events[:] = events
        inferred_roles = [i+1 for i,tid in enumerate(ids) if tid not in known]
        if not inferred_roles:
            tid = old_ids[inferred-1]
            inferred_roles = [ids.index(tid)+1]
        tracker.initialization['inferred_slot_ids'] = inferred_roles
        tracker.slots = new_slots
        for i,slot in enumerate(new_slots):
            slot.slot_id = i+1
            slot.geometry_inferred = False
            slot.three_point_prediction_origin = i+1 in inferred_roles
            if tracker.track_store is not None:
                record = tracker.track_store.tracks.get(ids[i])
                if record is not None and record['owner']==identity:
                    record['slot_id'] = i+1
                tracker.track_store.bind(ids[i],identity,i+1)
        tracker.byte_track_ids[:] = ids
        tracker.points = measured.copy()
        tracker.reference_points = measured.copy()
        tracker.canonical_points = measured.copy()
        tracker.group_transform = np.array([[1.,0.,0.],[0.,1.,0.]])
        tracker.initialization['numbering_reference_centers_xy'] = measured.tolist()
        tracker._formal_load_template = None
        tracker._load_corner_history = tracker._load_s4_geometry = None
        tracker._predicted_indices.clear()
        self.points = measured.copy()
        self.pending = None
        self.diagnostic.update(status='inferred_quartet_rebound',discarded_prediction_events=discarded,
                               previous_track_ids=old_ids)
        return dict(enumerate(ordered))
