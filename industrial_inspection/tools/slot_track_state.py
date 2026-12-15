"""Record YOLO state evidence by persistent ByteTrack ID before S numbering."""
from __future__ import annotations

from copy import deepcopy
from collections import deque
from dataclasses import dataclass, field
from math import dist

import cv2
import numpy as np

from industrial_inspection.tools.slot_group_tracker import SLOT_STATES, SlotState, slot_layout_error
from industrial_inspection.tools.slot_unload_state_review import state_observation


@dataclass
class RoiEdgeTrack:
    """Visual evidence held until the track and its neighbours have slot numbers."""

    last_seen: float
    center: tuple
    state: SlotState = field(default_factory=lambda: SlotState(0))
    candidate_peers: set = field(default_factory=set)
    confirmed_peers: set = field(default_factory=set)
    candidate_used_edge: bool = False
    confirmed_used_edge: bool = False
    first_change: tuple | None = None
    events: list = field(default_factory=list)

    def observe(self, state, confidence, now, peers, outside, rules, *, phase=None):
        if state == 'unknown':
            self.miss(now)
            return
        previous = self.state.confirmed
        if state == previous:
            self.first_change = None
        elif previous != 'unknown' and self.first_change is None:
            self.first_change = (now, peers)
        common_peers = self.candidate_peers & peers
        if state == self.state.candidate and len(common_peers) >= 2:
            self.candidate_peers = common_peers
            self.candidate_used_edge |= outside
        else:
            if state == self.state.candidate:
                self.miss(now)
            self.candidate_peers = set(peers)
            self.candidate_used_edge = outside
        baseline_peers = self.confirmed_peers
        event = self.state.observe(state, now, confidence, 'detected',
                                   rules.confirm_seconds, rules.visual_confirmation_frames(state, previous, phase=phase))
        if event is not None:
            if self.confirmed_used_edge or self.candidate_used_edge:
                self.events.append((event, baseline_peers, self.candidate_peers.copy(), self.first_change))
            self.first_change = None
        if self.state.state != 'unknown':
            self.confirmed_peers = self.candidate_peers.copy()
            self.confirmed_used_edge = self.candidate_used_edge

    def miss(self, now):
        self.state.observe('unknown', now, None, 'not_detected', 0, 1)


@dataclass
class InitialEdgeSlot:
    """Hold one geometrically supported G1 edge slot across a ByteTrack gap."""

    center: np.ndarray
    peers: dict
    last_seen: float
    frames: int = 0
    track_ids: set = field(default_factory=set)
    state: SlotState = field(default_factory=lambda: SlotState(0))
    filled_at: float | None = None
    first_empty_at: float | None = None

    @classmethod
    def review(cls, previous, objects, untracked, now, tracker, contour, in_edge_strip, distance_limit):
        hands = [obj for obj in objects if obj['class_name'] == 'hand']

        def reliable(candidates):
            return [obj for obj in tracker._candidates(candidates)
                    if not obj['conflict'] and obj.get('detection_source') != 'local_crop'
                    and not tracker._occluded(obj, hands)]

        tracked = reliable(obj for obj in objects if obj.get('track_id') is not None)
        inside = [obj for obj in tracked if cv2.pointPolygonTest(contour, tuple(obj['center']), False) >= 0]
        peers = {obj['track_id']: np.asarray(obj['center']) for obj in inside}
        if previous is not None and now-previous.last_seen > tracker.initialization_history_seconds:
            previous = None
        expected = None
        if previous is not None:
            common = peers.keys() & previous.peers.keys()
            if len(common) >= 2:
                motion = np.array([peers[tid]-previous.peers[tid] for tid in common])
                shift = np.median(motion, axis=0)
                if (np.linalg.norm(shift) <= distance_limit
                        and np.count_nonzero(np.linalg.norm(motion-shift, axis=1) <= distance_limit/2) >= 2):
                    expected = previous.center+shift

        has_three_peers = len(inside) == len(peers) == 3
        verified_position = previous is not None and previous.frames >= max(3, tracker.initialization_frames)

        def fits(obj):
            if (not in_edge_strip(obj['center']) or (previous is not None and
                    (expected is None or np.linalg.norm(obj['center']-expected) > distance_limit))):
                return False
            # Two consistent peers can maintain an established ID. A new or
            # missing ID must still have three measured peers and a valid layout.
            if verified_position and obj.get('track_id') in previous.track_ids:
                return True
            return has_three_peers and slot_layout_error([*peers.values(), obj['center']]) is not None

        candidates = [obj for obj in tracked if fits(obj)] if 2 <= len(inside) <= 3 else []
        if not candidates and has_three_peers and previous is not None and previous.filled_at is not None:
            candidates = [obj for obj in reliable(untracked) if obj.get('track_id') is None and fits(obj)]
        if len(candidates) != 1:
            if previous is not None:
                previous.state.observe('unknown', now, None, 'not_detected', 0, 1)
            return previous, None

        obj, = candidates
        center = np.asarray(obj['center'])
        evidence = previous if previous is not None else cls(center, peers, now)
        track_id = obj.get('track_id')
        observation, state_confidence, _ = state_observation(obj)
        if observation == 'filled':
            evidence.first_empty_at = None
        elif observation == 'empty' and evidence.filled_at is not None and evidence.first_empty_at is None:
            evidence.first_empty_at = now
        if track_id is None:
            evidence.state.observe('unknown', now, None, 'not_detected', 0, 1)
            return evidence, None

        if now-evidence.last_seen > .25 and evidence.filled_at is None:
            evidence.frames = 0
        evidence.frames += 1
        evidence.track_ids.add(track_id)
        evidence.center, evidence.peers, evidence.last_seen = center, peers, now
        evidence.state.observe(observation, now, state_confidence, 'detected',
                               tracker.confirm_seconds,
                               tracker.visual_confirmation_frames(observation, evidence.state.confirmed))
        if observation == evidence.state.confirmed == 'filled':
            evidence.filled_at = now
        if evidence.frames < max(3, tracker.initialization_frames):
            return evidence, None
        return evidence, dict(obj, initial_edge_slot=True, edge_filled_at=evidence.filled_at,
                              edge_first_empty_at=evidence.first_empty_at)


class SlotTrackStateStore:
    """A track's visual history is independent of its group/slot assignment."""

    def __init__(self, tracker, contour, *, reidentification_enabled=False,
                 reidentification_max_gap_seconds=15.0,
                 reidentification_max_distance_px=40.0, edge_evidence_px=0.0):
        self.rules = tracker
        self.contour = contour
        self.tracks = {}
        self.closed = set()
        self.rejected = {}
        self.reidentification_enabled = bool(reidentification_enabled)
        self.visit_continuity_enabled = False
        self.reidentification_max_gap_seconds = float(reidentification_max_gap_seconds)
        self.reidentification_max_distance_px = float(reidentification_max_distance_px)
        self.aliases = {}
        self.reidentification_events = []
        # ByteTrack may reuse a numeric ID after a gap.  Keep the old owned
        # segment for audit when the new, spatially distinct segment is opened.
        self.archived_segments = {}
        self._seen_this_frame = set()
        self.edge_evidence_px = edge_evidence_px
        self._edge_identity = None
        self._edge_tracks = {}
        self._edge_inside_ids = set()
        self._edge_frame_at = None
        self._motion_history = deque()
        self._motion_evidence = {}

    def __deepcopy__(self, memo):
        return self

    def observe(self, objects, now, enabled=True, reentry_allowed=None, *, phase=None):
        hands = [o for o in objects if o['class_name'] == 'hand']
        candidates = self.rules._candidates(objects)
        self._observe_motion(candidates, now, enabled, hands)
        accepted = {obj.get('track_id') for obj in candidates}
        self.rejected = {obj['track_id']: 'duplicate_slot_detection' for obj in objects
                         if obj['class_name'] in SLOT_STATES and obj.get('track_id') is not None
                         and obj['track_id'] not in accepted}
        seen = set()
        for obj in candidates:
            track_id = obj.get('track_id')
            if track_id is None:
                continue
            track_id = int(track_id)
            seen.add(track_id)
            inside = cv2.pointPolygonTest(self.contour, tuple(obj['center']), False) >= 0
            record = self.tracks.get(track_id)
            if (record is not None and record['owner'] in self.closed and inside
                    and now-record['last_inside'] > self.rules.lost_seconds
                    and (reentry_allowed is None or reentry_allowed(obj['center']))):
                if self.visit_continuity_enabled:
                    self.split_reused_id(track_id,record,record.get('slot_id') or 0,now,now,
                                         method='closed_track_new_observation_visit')
                    record=self.tracks[track_id]
                else:
                    record = None
            if record is None:
                record = dict(state=SlotState(0), previous=SlotState(0), events=[],
                              imported=set(), owner=None, slot_id=None,
                              first_seen=float(now), last_seen=float(now),
                              last_inside=float(now), reliable_since=None, reliable_count=0,
                              logical_track_id=track_id, reidentified_from_track_id=None,
                              reid_gap_seconds=None, reid_method=None,
                              segment_index=len(self.archived_segments.get(track_id, ())))
                self.tracks[track_id] = record
            if now-record['last_seen'] > self.rules.lost_seconds and record['owner'] is None:
                record['state'] = SlotState(0)
                record['events'].clear()
                record['reliable_since'], record['reliable_count'] = None, 0
            record['previous'] = deepcopy(record['state'])
            gap = now-record['last_seen']
            record.update(last_seen=float(now), center=list(obj['center']), xyxy=list(obj['xyxy']))
            if inside:
                record['last_inside'] = float(now)
            state, reason = 'unknown', 'not_detected'
            if not enabled:
                reason = 'inspection_paused'
            elif not inside and not obj.get('initial_edge_slot'):
                reason = 'outside_roi'
            elif obj['conflict']:
                reason = 'empty_filled_conflict'
            elif self.rules._occluded(obj, hands):
                reason = 'hand_occlusion'
            else:
                state, _, reason = state_observation(obj)
            if state != 'unknown':
                if record['reliable_since'] is None or gap > .25:
                    record['reliable_since'], record['reliable_count'] = float(now), 0
                record['reliable_count'] += 1
            else:
                record['reliable_since'], record['reliable_count'] = None, 0
            state_confidence = state_observation(obj)[1] if state != 'unknown' else None
            event = record['state'].observe(state, now, state_confidence, reason,
                                           self.rules.confirm_seconds, self.rules.visual_confirmation_frames(
                                               state, record['state'].confirmed,
                                               phase=record['owner'][0] if record['owner'] is not None else phase),
                                           visual_track_id=track_id)
            if event is not None:
                motion = self.motion_evidence(track_id, now)
                if motion:
                    event['motion_support_track_ids'] = motion
                if obj.get('unload_state_review') is not None:
                    event['unload_state_review'] = obj['unload_state_review']
                record['events'].append({**event, 'byte_track_id': track_id})
        for track_id, record in self.tracks.items():
            if track_id not in seen:
                record['previous'] = deepcopy(record['state'])
                record['state'].observe('unknown', now, None, 'not_detected',
                                        self.rules.confirm_seconds, self.rules.minimum_frames)
                record['reliable_since'], record['reliable_count'] = None, 0
        self._seen_this_frame = seen

    def _observe_motion(self, candidates, now, enabled, hands):
        """Require two real centers to move together; one shrinking box is insufficient."""
        if not enabled:
            self._motion_history.clear()
            self._motion_evidence.clear()
            return
        measured = {obj['track_id']: obj for obj in candidates if obj.get('track_id') is not None
                    and not obj['conflict'] and obj.get('detection_source') != 'local_crop'
                    and not self.rules._occluded(obj, hands)}
        points = {tid: np.asarray(obj['center'], dtype=float) for tid, obj in measured.items()}
        classes = {tid: obj['class_name'] for tid, obj in measured.items()}
        history = self._motion_history
        history.append((now, points, classes))
        while history and now-history[0][0] > .35:
            history.popleft()
        heights = [obj['xyxy'][3]-obj['xyxy'][1] for obj in measured.values()]
        threshold = max(4., .12*float(np.median(heights))) if heights else 4.
        for at, previous, prior_classes in history:
            if now-at < .15:
                continue
            vectors = {tid: point-previous[tid] for tid, point in points.items() if tid in previous
                       and np.linalg.norm(point-previous[tid]) >= threshold}
            for tid, vector in vectors.items():
                for peer, other in vectors.items():
                    if (tid != peer and classes[peer] == prior_classes[peer]
                            and .5 <= np.linalg.norm(vector)/np.linalg.norm(other) <= 2.
                            and np.dot(vector, other) >= .8*np.linalg.norm(vector)*np.linalg.norm(other)):
                        self._motion_evidence[tid] = (now, [tid, peer])
                        break
        self._motion_evidence = {tid: value for tid, value in self._motion_evidence.items()
                                 if now-value[0] <= .35}

    def motion_evidence(self, track_id, at):
        evidence = self._motion_evidence.get(track_id)
        return list(evidence[1]) if evidence is not None and 0 <= at-evidence[0] <= .35 else []

    def observe_roi_edge(self, objects, now, identity, enabled, blocked_ids):
        """Keep edge evidence separate from the normal track state and geometry."""
        if not self.edge_evidence_px:
            return
        if identity != self._edge_identity:
            self._edge_tracks.clear()
            self._edge_inside_ids.clear()
            self._edge_frame_at = None
            self._edge_identity = identity
        candidates, peers = {}, set()
        if enabled:
            hands = [obj for obj in objects if obj['class_name'] == 'hand']
            for obj in self.rules._candidates(objects):
                track_id = obj.get('track_id')
                if (track_id is None or track_id in blocked_ids or self.owner(track_id) not in (None, identity)
                        or obj['conflict'] or obj.get('detection_source') == 'local_crop'
                        or self.rules._occluded(obj, hands)):
                    continue
                distance = cv2.pointPolygonTest(self.contour, tuple(obj['center']), True)
                if distance >= 0:
                    peers.add(track_id)
                if distance >= -self.edge_evidence_px:
                    candidates[track_id] = (obj, distance < 0)
        for track_id, (obj, outside) in candidates.items():
            support = peers - {track_id}
            if len(support) < 2:
                continue
            history = self._edge_tracks.get(track_id)
            if history is None and not outside:
                continue
            center = tuple(obj['center'])
            x1, y1, x2, y2 = obj['xyxy']
            max_jump = max(2*self.edge_evidence_px, max(x2-x1, y2-y1)/2)
            if (history is None or now-history.last_seen > self.rules.lost_seconds
                    or dist(center, history.center) > max_jump):
                history = self._edge_tracks[track_id] = RoiEdgeTrack(now, center)
                prior = self.tracks.get(track_id)
                prior_peers = self._edge_inside_ids - {track_id}
                if (prior is not None and track_id in self._edge_inside_ids and len(prior_peers) >= 2
                        and prior['state'].state != 'unknown' and prior['last_seen'] == self._edge_frame_at
                        and now-prior['last_seen'] <= self.rules.lost_seconds
                        and dist(center, prior['center']) <= max_jump):
                    history.state.confirmed = prior['state'].state
                    history.state.evidence_time = prior['state'].evidence_time
                    history.confirmed_peers = prior_peers
            history.last_seen, history.center = now, center
            state, confidence, _ = state_observation(obj)
            history.observe(state, confidence, now, support, outside, self.rules, phase=identity[0])
        for track_id, history in list(self._edge_tracks.items()):
            if now-history.last_seen > self.rules.lost_seconds:
                del self._edge_tracks[track_id]
            elif history.last_seen != now:
                history.miss(now)
        self._edge_inside_ids, self._edge_frame_at = peers, now

    def restore_roi_edge_events(self, tracker, now):
        """Publish an edge event only after its track and peers belong to this group."""
        identity = (tracker.phase, tracker.group_id)
        if tracker.identity_lost or identity != self._edge_identity:
            return []
        group_ids = {track_id for track_id in tracker.byte_track_ids if self.owner(track_id) == identity}
        events = []
        for slot, track_id in zip(tracker.slots, tracker.byte_track_ids):
            if (slot.pending_visual_event is not None
                    or slot.slot_id == 4 and tracker._pending_s4_unload is not None):
                continue
            history = self._edge_tracks.get(track_id)
            if history is None or self.owner(track_id) != identity:
                continue
            peers = group_ids - {track_id}
            for event, baseline_support, target_support, first_change in history.events:
                if (event['action'] != tracker.phase or len(baseline_support & peers) < 2
                        or len(target_support & peers) < 2 or any(
                            old['slot_id'] == slot.slot_id and old['action'] == tracker.phase
                            for old in tracker.events)):
                    continue
                confirmed_at = event['confirmed_at']
                if (slot.confirmed_at is not None and slot.confirmed_at > confirmed_at
                        and slot.confirmed != event['to']):
                    continue
                accepted = {**event, 'slot_id': slot.slot_id, 'byte_track_id': track_id,
                            'group_id': tracker.group_id, 'phase': tracker.phase,
                            'expected_action': True, 'reported_at': float(now),
                            'recovered_before_initialization': confirmed_at < tracker.initialization.get(
                                'initialized_at', now),
                            'reason': 'roi_edge_visual_confirmation'}
                if first_change is not None and len(first_change[1] & peers) >= 2:
                    accepted['time_upper'] = min(event['time_upper'], first_change[0])
                if slot.confirmed_at is None or slot.confirmed_at <= confirmed_at:
                    slot.confirmed = event['to']
                    slot.confirmed_at = slot.evidence_time = confirmed_at
                    slot.confirmed_since = event['time_upper']
                    slot.confirmation_source = 'yolo'
                tracker.events.append(accepted)
                events.append(accepted)
        return events

    def owner(self, track_id):
        record = self.tracks.get(track_id)
        return None if record is None else record['owner']

    def split_reused_id(self, track_id, old_record, target_slot, now, first_seen, *,
                        method='bytetrack_id_reused_after_gap'):
        """Open a new segment for an ID reused at another physical slot."""
        track_id = int(track_id)
        archived = self.archived_segments.setdefault(track_id, [])
        archived.append(deepcopy(old_record))
        old_owner = old_record['owner']
        self.aliases.pop(track_id, None)
        self._edge_tracks.pop(track_id, None)
        self.tracks[track_id] = dict(
            state=SlotState(0), previous=SlotState(0), events=[], imported=set(),
            owner=None, slot_id=None, first_seen=float(now), last_seen=float(now),
            last_inside=float(now), reliable_since=None, reliable_count=0,
            logical_track_id=track_id, reidentified_from_track_id=None,
            reid_gap_seconds=None, reid_method=None,
            segment_index=len(archived))
        self.reidentification_events.append({
            'track_id': track_id, 'segment_index': len(archived),
            'previous_group_id': None if old_owner is None else old_owner[1],
            'previous_phase': None if old_owner is None else old_owner[0],
            'previous_slot_id': old_record['slot_id'], 'slot_id': int(target_slot),
            'gap_seconds': round(float(first_seen-old_record['last_seen']), 6),
            'first_seen': float(first_seen),
            'method': method, 'at': float(now)})

    def bind(self, track_id, identity, slot_id=None, *, center=None, now=None):
        record = self.tracks.get(track_id)
        if record is None or record['owner'] not in (None, identity):
            return False
        record['owner'] = identity
        if slot_id is not None:
            record['slot_id'] = slot_id
            self._try_reidentify(record, int(track_id), identity, int(slot_id), center, now)
        return True

    def continue_observation(self, old_id, new_id, identity, now, *, slot_id=None):
        """A geometry-verified ID change does not create another logical slot."""
        old,new=self.tracks.get(old_id),self.tracks.get(new_id)
        if (not self.reidentification_enabled or old is None or new is None
                or old_id in self._seen_this_frame or identity in self.closed
                or old['owner'] not in (None,identity) or new['owner'] not in (None,identity)
                or not 0<now-old['last_seen']<=self.reidentification_max_gap_seconds
                or new.get('reidentified_from_track_id') is not None
                or (slot_id is not None and old.get('slot_id') not in (None,slot_id))):
            return False
        logical_id=int(old.get('logical_track_id') or old_id)
        new.update(logical_track_id=logical_id,reidentified_from_track_id=old_id,
                   reid_gap_seconds=round(now-old['last_seen'],6),reid_method='same_visit_slot_geometry')
        self.aliases[new_id]=logical_id
        self.reidentification_events.append(dict(track_id=new_id,logical_track_id=logical_id,
            reidentified_from_track_id=old_id,group_id=identity[1],phase=identity[0],slot_id=slot_id,
            gap_seconds=new['reid_gap_seconds'],method='same_visit_slot_geometry',at=now))
        return True

    def _try_reidentify(self, record, track_id, identity, slot_id, center, now):
        """Attach a new ByteTrack ID to a prior logical ID using slot geometry."""
        if (not self.reidentification_enabled or center is None or now is None
                or record.get('reidentified_from_track_id') is not None):
            return False
        try:
            center = [float(center[0]), float(center[1])]
            now = float(now)
        except (TypeError, ValueError, IndexError):
            return False
        candidates = []
        for old_id, old in self.tracks.items():
            if int(old_id) == track_id or int(old_id) in self._seen_this_frame:
                continue
            if old.get('owner') != identity or old.get('slot_id') != slot_id:
                continue
            old_center = old.get('center')
            old_seen = old.get('last_seen')
            if old_center is None or old_seen is None:
                continue
            gap = now - float(old_seen)
            if gap <= 0.0 or gap > self.reidentification_max_gap_seconds:
                continue
            distance = ((center[0] - float(old_center[0])) ** 2
                        + (center[1] - float(old_center[1])) ** 2) ** .5
            if distance <= self.reidentification_max_distance_px:
                candidates.append((distance, -float(old_seen), int(old_id), gap))
        if not candidates:
            return False
        candidates.sort()
        distance, _, old_id, gap = candidates[0]
        # A second old record at almost the same location makes the identity
        # ambiguous; leave the new ByteTrack ID untouched in that case.
        if len(candidates) > 1 and candidates[1][0] - distance < 3.0:
            return False
        old = self.tracks[old_id]
        logical_id = int(old.get('logical_track_id') or old_id)
        record.update(logical_track_id=logical_id,
                      reidentified_from_track_id=old_id,
                      reid_gap_seconds=round(gap, 6),
                      reid_method='stationary_slot_geometry')
        self.aliases[track_id] = logical_id
        event = {'track_id': track_id, 'logical_track_id': logical_id,
                 'reidentified_from_track_id': old_id, 'group_id': identity[1],
                 'phase': identity[0], 'slot_id': slot_id,
                 'gap_seconds': round(gap, 6), 'distance_px': round(distance, 3),
                 'method': 'stationary_slot_geometry', 'at': now}
        self.reidentification_events.append(event)
        return True

    def logical_id(self, track_id):
        if track_id is None:
            return None
        record = self.tracks.get(int(track_id))
        return int(record.get('logical_track_id') or track_id) if record is not None else int(track_id)

    def release_candidate(self, track_id, identity):
        record = self.tracks.get(track_id)
        if record and record['owner'] == identity and record['slot_id'] is None:
            record['owner'] = None
            record['imported'].clear()

    def discard_candidate_events(self, track_id, identity, events):
        """Prevent cancelled provisional events from being imported again."""
        record = self.tracks.get(track_id)
        if record is not None and record['slot_id'] is None:
            self.discard_visual_events(track_id, identity, events)

    def discard_visual_events(self, track_id, identity, events, *, reason=None):
        """Remove cancelled evidence while preserving the import indices of surviving changes."""
        record = self.tracks.get(track_id)
        if record is None or record['owner'] not in (None, identity):
            return
        if reason is not None:
            record.setdefault('motion_reversal_reviews', []).append(
                {'reason': reason, 'events': deepcopy(list(events))})
        cancelled = {(event['action'], event['confirmed_at']) for event in events}
        retained = [(index, event) for index, event in enumerate(record['events'])
                    if (event['action'], event['confirmed_at']) not in cancelled]
        record['events'] = [event for _, event in retained]
        record['imported'] = {new_index for new_index, (index, _) in enumerate(retained)
                              if index in record['imported']}
        edge = self._edge_tracks.get(track_id)
        if edge is not None and self._edge_identity == identity:
            edge.events[:] = [entry for entry in edge.events
                              if (entry[0]['action'], entry[0]['confirmed_at']) not in cancelled]

    def restore(self, slot, track_id, identity, now, *, include_events=True):
        record = self.tracks.get(track_id)
        if record is None or not self.bind(track_id, identity):
            return []
        imported = getattr(slot, '_restored_track_ids', set())
        if track_id in imported:
            return []
        imported.add(track_id)
        slot._restored_track_ids = imported
        # A late-mapped slot may already have current-frame evidence.  That
        # must not prevent importing older state-change events from the track;
        # only restore the slot's visual state when it has no local evidence.
        if slot.confirmed == 'unknown' and not slot.candidate_count:
            prior = record['previous']
            for key in ('confirmed', 'evidence_time', 'confirmed_since', 'confirmed_at',
                        'confirmed_visual_track_id',
                        'candidate', 'candidate_since', 'candidate_count', 'candidate_visual_track_id', 'last_seen',
                        'confirmation_source'):
                setattr(slot, key, deepcopy(getattr(prior, key)))
        if not include_events:
            return []
        events = []
        for index, event in enumerate(record['events']):
            if event['confirmed_at'] >= now or index in record['imported']:
                continue
            record['imported'].add(index)
            events.append({**event, 'slot_id': slot.slot_id, 'group_id': identity[1],
                           'phase': identity[0], 'expected_action': event['action'] == identity[0],
                           'reported_at': float(now), 'recovered_before_initialization': True,
                           'reason': 'track_history_before_slot_mapping'})
        return events

    def describe(self, track_id):
        record = self.tracks.get(track_id)
        if record is None:
            return None
        state, owner = record['state'], record['owner']
        return dict(byte_track_id=track_id,
                    motion_reversal_reviews=deepcopy(record.get('motion_reversal_reviews', [])),
                    track_segment_index=record.get('segment_index', 0),
                    logical_track_id=record.get('logical_track_id', track_id),
                    reidentified_from_track_id=record.get('reidentified_from_track_id'),
                    reid_gap_seconds=record.get('reid_gap_seconds'),
                    reid_method=record.get('reid_method'),
                    state=state.state, observation=state.observation,
                    last_confirmed_state=state.confirmed, reason=state.reason,
                    confirmation_source=state.confirmation_source,
                    group_id=None if owner is None else owner[1],
                    phase=None if owner is None else owner[0], slot_id=record['slot_id'],
                    formal_slot_id=record['slot_id'], first_seen=record['first_seen'],
                    last_seen=record['last_seen'], center_xy=record.get('center'),
                    visual_event_count=len(record['events']))

    def visible_records(self, objects):
        return [record for track_id in dict.fromkeys(o.get('track_id') for o in objects
                if o['class_name'] in SLOT_STATES) if track_id is not None
                for record in [self.describe(track_id)] if record is not None]
