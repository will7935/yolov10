"""A new geometric member must not inherit a missing member's operations."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools import slot_group_tracker as tracker_module
from industrial_inspection.tools.slot_track_state import SlotTrackStateStore
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class ProvisionalCandidateReplacementTests(unittest.TestCase):
    def make(self, *, missing_since=0., new_center=(350., 100.)):
        parent = SlotGroupTracker(phase='unload', lost_seconds=1.2)
        provisional = SlotGroupTracker(CENTERS, phase='unload', lost_seconds=1.2)
        provisional._region_formal_numbering = False
        provisional.byte_track_ids = [1, 2, 3, 4]
        for slot in provisional.slots:
            slot.confirmed = 'filled'
        provisional.slots[1].confirmed = 'empty'
        provisional.slots[1].load_contact_pending = True
        provisional.slots[1].load_contact_count = 3
        provisional.events = [dict(slot_id=2, byte_track_id=2, action='unload', confirmed_at=.1),
                              dict(slot_id=3, byte_track_id=3, action='unload', confirmed_at=.2)]
        parent._provisional = provisional
        parent._initial_seen = set(range(4))
        parent._provisional_last_real_centers = {i: pt.copy() for i, pt in enumerate(CENTERS)}
        parent._provisional_missing_since = {1: missing_since}
        parent._pending_numbering_points = CENTERS.copy()
        parent._pending_numbering_order = np.arange(4)
        points = CENTERS.copy()
        points[1] = new_center
        objects = [detection(i, 'filled', points, track_id=90 if i == 2 else i) for i in range(1,5)]
        return parent, provisional, provisional._candidates(objects)

    def test_expired_replacement_accepts_geometry_but_resets_only_replaced_evidence(self):
        parent, p, candidates = self.make()
        peers = [p.slots[i] for i in (0,2,3)]
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        self.assertEqual(p.byte_track_ids[1], 90)
        self.assertEqual(p.slots[1].confirmed, 'unknown')
        self.assertFalse(p.slots[1].load_contact_pending)
        self.assertEqual([event['slot_id'] for event in p.events], [3])
        self.assertTrue(all(slot is p.slots[i] for slot, i in zip(peers, (0,2,3))))
        self.assertIsNone(parent._pending_numbering_order)
        self.assertEqual(parent.initialization['provisional_candidate_replacement']['discarded_event_count'], 1)

    def test_short_nearby_id_gap_preserves_original_state_contact_and_events(self):
        parent, p, candidates = self.make(new_center=(205., 103.))
        original = p.slots[1]
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, .5, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        self.assertIs(p.slots[1], original)
        self.assertEqual(p.slots[1].confirmed, 'empty')
        self.assertTrue(p.slots[1].load_contact_pending)
        self.assertEqual(len(p.events), 2)
        self.assertIsNone(parent.initialization['provisional_candidate_replacement'])

    def test_even_nearby_new_id_cannot_revive_an_expired_identity(self):
        parent, p, candidates = self.make(new_center=(205., 103.))
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        self.assertEqual(p.slots[1].confirmed, 'unknown')
        self.assertEqual([event['slot_id'] for event in p.events], [3])

    def test_old_id_visible_outside_initial_candidates_blocks_nearby_id_continuation(self):
        parent, p, candidates = self.make(new_center=(205., 103.))
        parent.track_store = SimpleNamespace(_seen_this_frame={2, 90})
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, .5, [])
        self.assertNotIn(1, matches)
        self.assertEqual(p.byte_track_ids[1], 2)

    def test_far_candidate_waits_for_the_existing_recovery_window(self):
        parent, p, candidates = self.make()
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, .5, [])
        self.assertNotIn(1, matches)
        self.assertEqual(p.byte_track_ids[1], 2)
        self.assertEqual(len(p.events), 2)

    def test_first_real_box_of_an_inferred_corner_keeps_its_contact_evidence(self):
        parent, p, candidates = self.make(new_center=(205., 103.))
        p.byte_track_ids[1] = None
        p.slots[1].geometry_inferred = True
        original = p.slots[1]
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        self.assertIs(p.slots[1], original)
        self.assertTrue(p.slots[1].load_contact_pending)

    def test_discarded_events_cannot_be_imported_again_from_shared_history(self):
        parent, p, candidates = self.make()
        store = SlotTrackStateStore(p, np.float32([[0,0],[500,0],[500,500],[0,500]]))
        objects = [detection(i, 'filled', track_id=i) for i in range(1,5)]
        store.observe(objects, 0.)
        old_event = p.events[0].copy()
        store.tracks[2]['events'] = [old_event]
        store.bind(2, ('unload',1))
        parent.track_store = store
        store._seen_this_frame = set()
        parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(store.tracks[2]['events'], [])
        self.assertIsNone(store.tracks[2]['owner'])
        self.assertEqual(store.restore(p.slots[1], 2, ('unload',1), 1.4), [])

    def predicted(self, **kwargs):
        parent, p, candidates = self.make(**kwargs)
        p.byte_track_ids[1] = None
        p.slots[1].geometry_inferred = True
        parent._provisional_inferred_slot_ids = {1}
        return parent, p, candidates

    def test_expired_predicted_slot_cannot_be_replaced_by_far_convex_geometry(self):
        parent, p, candidates = self.predicted()
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 10., [])
        self.assertNotIn(1, matches)
        self.assertIsNone(p.byte_track_ids[1])
        self.assertIn(90, parent._provisional_quarantined_track_ids)
        self.assertIn(90, parent.initialization['predicted_slot_binding_review'][0]['distance_rejected_track_ids'])

    def test_validated_edge_flag_cannot_bypass_prediction_distance(self):
        parent, p, candidates = self.predicted()
        candidates[1]['initial_edge_slot'] = True
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 10., [])
        self.assertNotIn(1, matches)

    def test_prediction_uses_current_three_real_support_positions(self):
        parent, p, _ = self.predicted()
        shifted = CENTERS+[70., 0.]
        candidates = p._candidates([detection(i, 'filled', shifted,
            track_id=90 if i == 2 else i) for i in range(1,5)])
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        review = parent.initialization['predicted_slot_binding_review'][0]
        self.assertEqual(review['prediction_source'], 'three_real_supports')
        np.testing.assert_allclose(review['predicted_center_xy'], shifted[1])

    def test_fixed_distance_threshold_is_adjustable(self):
        with patch.object(tracker_module, 'PREDICTED_SLOT_BIND_MAX_DISTANCE_PX', 10.):
            parent, p, candidates = self.predicted(new_center=(220., 100.))
            matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
            self.assertNotIn(1, matches)
        parent, p, candidates = self.predicted(new_center=(220., 100.))
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        with patch.object(tracker_module, 'PREDICTED_SLOT_BIND_MAX_DISTANCE_PX', 80.):
            parent, p, candidates = self.predicted(new_center=(260., 100.))
            matches, *_ = parent._reconcile_provisional_candidates(p, candidates, .5, [])
            self.assertEqual(candidates[matches[1]]['track_id'], 90)

    def test_small_spacing_does_not_shrink_fixed_threshold_and_boundary_is_inclusive(self):
        for offset, expected in ((35., True), (40., True), (40.1, False)):
            with self.subTest(offset=offset):
                parent, p, _ = self.predicted()
                points = CENTERS*.6
                p.points = points.copy()
                p.reference_points = points.copy()
                points[1] += [offset, 0.]
                candidates = p._candidates([detection(i, 'filled', points,
                    track_id=90 if i == 2 else i) for i in range(1,5)])
                matches, *_ = parent._reconcile_provisional_candidates(p, candidates, .5, [])
                self.assertEqual(1 in matches, expected)
                self.assertEqual(parent.initialization['predicted_slot_binding_review'][0]['distance_limit_px'], 40.)

    def test_three_supports_refresh_prediction_when_perspective_changes(self):
        parent, p, _ = self.predicted()
        changed = CENTERS @ np.array([[1., 0.], [.6, .5]])
        candidates = p._candidates([detection(i, 'filled', changed,
            track_id=90 if i == 2 else i) for i in range(1,5)])
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        np.testing.assert_allclose(parent.initialization['predicted_slot_binding_review'][0][
            'predicted_center_xy'], changed[1])

    def test_two_close_candidates_wait_instead_of_using_first_one(self):
        parent, p, candidates = self.predicted(new_center=(205., 103.))
        other = CENTERS.copy()
        other[1] = [206., 104.]
        candidates += p._candidates([detection(2, 'filled', other, track_id=91)])
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 1.3, [])
        self.assertNotIn(1, matches)

    def test_first_nearby_real_frame_keeps_prediction_contact_after_long_wait(self):
        parent, p, candidates = self.predicted(new_center=(205., 103.))
        original = p.slots[1]
        matches, *_ = parent._reconcile_provisional_candidates(p, candidates, 10., [])
        self.assertEqual(candidates[matches[1]]['track_id'], 90)
        self.assertIs(p.slots[1], original)
        self.assertTrue(original.load_contact_pending)

    def wrong_corner(self):
        parent, p, candidates = self.predicted(new_center=(200.,100.))
        p.points[1] = p.reference_points[1] = [200.,300.]
        parent.initialization['initial_centers_xy'] = p.points.tolist()
        parent.machine_center = np.array([300.,300.])
        return parent, p, candidates

    def test_stable_real_quartet_can_correct_missing_corner_without_old_prediction_events(self):
        parent, p, candidates = self.wrong_corner()
        parent.geometry_initialization_seconds = .3
        peers = [p.slots[i] for i in (0,2,3)]
        for now in (0.,.04,.08):
            matches, *_ = parent._reconcile_provisional_candidates(p,candidates,now,[])
            self.assertNotIn(1,matches)
        matches, *_ = parent._reconcile_provisional_candidates(p,candidates,.108,[])
        self.assertEqual(candidates[matches[1]]['track_id'],90)
        self.assertEqual(p.slots[1].confirmed,'unknown')
        self.assertFalse(p.slots[1].load_contact_pending)
        self.assertEqual([e['slot_id'] for e in p.events],[3])
        self.assertTrue(all(slot is p.slots[i] for slot,i in zip(peers,(0,2,3))))
        self.assertNotIn(90,parent._provisional_quarantined_track_ids)
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['status'],'accepted')
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['required_seconds'],.1)
        self.assertEqual(parent.initialization['provisional_candidate_replacement']['reason'],'reviewed_real_quartet')
        self.assertIsNone(parent._pending_numbering_order)

    def test_real_quartet_review_does_not_accept_occluded_paused_or_extra_candidates(self):
        for kind in ('occluded','paused','ambiguous','outside','disabled','old_owner'):
            with self.subTest(kind=kind):
                parent,p,candidates = self.wrong_corner()
                hands = [dict(class_name='hand',confidence=.9,xyxy=[80,80,120,120])] if kind=='occluded' else []
                if kind=='ambiguous':
                    candidates += p._candidates([detection(2,'filled',track_id=91)])
                if kind=='old_owner':
                    parent.track_store=SimpleNamespace(owner=lambda tid: ('unload',0) if tid==90 else None)
                roi=np.float32([[0,0],[150,0],[150,250],[0,250]]) if kind=='outside' else None
                with patch.object(tracker_module.process_config,'PREDICTED_SLOT_QUARTET_REVIEW_ENABLED',kind!='disabled'):
                    for now in (0.,.1,.2,.4):
                        matches,*_ = parent._reconcile_provisional_candidates(p,candidates,now,hands,
                            enabled=kind!='paused',roi_contour=roi)
                self.assertNotIn(1,matches)
                self.assertIsNone(p.byte_track_ids[1])

    def test_real_quartet_review_restarts_after_candidate_changes(self):
        parent,p,candidates = self.wrong_corner()
        for now in (0.,.05):
            parent._reconcile_provisional_candidates(p,candidates,now,[])
        candidates[1]['track_id']=91
        matches,*_ = parent._reconcile_provisional_candidates(p,candidates,.11,[])
        self.assertNotIn(1,matches)
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['stable_frames'],1)

    def test_quartet_jitter_restarts_geometry_frames_without_resetting_unbroken_identity_age(self):
        parent,p,candidates = self.wrong_corner()
        for now in (0.,.1):
            parent._reconcile_provisional_candidates(p,candidates,now,[])
        candidates[1]['center'] = [218.,100.]
        matches,*_ = parent._reconcile_provisional_candidates(p,candidates,.2,[])
        self.assertNotIn(1,matches)
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['stable_frames'],1)
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['candidate_set_since'],0.)
        matches,*_ = parent._reconcile_provisional_candidates(p,candidates,.25,[])
        self.assertNotIn(1,matches)
        matches,*_ = parent._reconcile_provisional_candidates(p,candidates,.31,[])
        self.assertIn(1,matches)

    def joint_hypotheses(self):
        parent,p,candidates = self.wrong_corner()
        p.points[2] = p.reference_points[2] = [120.,80.]
        parent._provisional_missing_since[2] = 0.
        candidates[2]['track_id'] = 91
        p.events.append(dict(slot_id=4,byte_track_id=4,action='unload',confirmed_at=.3))
        return parent,p,candidates

    def test_joint_review_replaces_expired_real_member_and_bad_corner_together(self):
        parent,p,candidates = self.joint_hypotheses()
        original_peers=[p.slots[i] for i in (0,3)]
        for now in (1.3,1.35):
            parent._reconcile_provisional_candidates(p,candidates,now,[])
            self.assertEqual(p.byte_track_ids,[1,None,3,4])
        matches,*_=parent._reconcile_provisional_candidates(p,candidates,1.41,[])
        self.assertEqual(p.byte_track_ids,[1,90,91,4])
        self.assertEqual(set(matches),{0,1,2,3})
        self.assertEqual([e['slot_id'] for e in p.events],[4])
        self.assertTrue(all(p.slots[i] is slot for i,slot in zip((0,3),original_peers)))
        self.assertTrue(all(p.slots[i].confirmed=='unknown' for i in (1,2)))
        review=parent.initialization['predicted_slot_quartet_review']
        self.assertEqual(review['replacement_slot_indices'],[1,2])
        self.assertEqual(len(review['member_replacements']),2)
        self.assertEqual(review['member_replacements'][1]['from_track_id'],3)

    def test_joint_review_waits_for_existing_real_id_recovery_window(self):
        parent,p,candidates=self.joint_hypotheses()
        for now in (.1,.2,.3,.5):
            parent._reconcile_provisional_candidates(p,candidates,now,[])
        self.assertEqual(p.byte_track_ids,[1,None,3,4])

    def test_joint_review_short_gap_never_counts_a_held_quartet_as_new_measurement(self):
        parent,p,candidates=self.joint_hypotheses()
        parent._reconcile_provisional_candidates(p,candidates,1.3,[])
        partial=candidates[:2]+candidates[3:]
        parent._reconcile_provisional_candidates(p,partial,1.35,[])
        self.assertTrue(parent.initialization['predicted_slot_quartet_review']['measurement_held'])
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['stable_frames'],1)
        for now in (1.4,1.61):
            parent._reconcile_provisional_candidates(p,candidates,now,[])
        self.assertEqual(p.byte_track_ids,[1,90,91,4])

    def test_joint_review_expired_measurement_cannot_finish_rebuilding(self):
        parent,p,candidates=self.joint_hypotheses()
        parent._reconcile_provisional_candidates(p,candidates,1.3,[])
        parent._reconcile_provisional_candidates(p,candidates[:2]+candidates[3:],1.6,[])
        parent._reconcile_provisional_candidates(p,candidates,1.7,[])
        self.assertEqual(p.byte_track_ids,[1,None,3,4])
        self.assertEqual(parent.initialization['predicted_slot_quartet_review']['stable_frames'],1)


if __name__ == '__main__':
    unittest.main()
