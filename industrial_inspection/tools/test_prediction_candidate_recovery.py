"""Excluded boxes may fill a predicted gap without replacing real slots."""
import unittest
from types import SimpleNamespace

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, ROI, box


class PredictionCandidateRecoveryTests(unittest.TestCase):
    def make(self, supports=(0,1,2), owner=('load',1), reason='previous_group_track'):
        tracker=SlotGroupTracker(REFERENCE,group_id=2,phase='load',
            initialization_frames=2,geometry_initialization_seconds=.1)
        tracker.byte_track_ids=[101+i if i in supports else None for i in range(4)]
        for i,slot in enumerate(tracker.slots):slot.geometry_inferred=i not in supports
        sequence=RoiGroupSequence(tracker,ROI)
        sequence.state='active';sequence._hands=[]
        raw=[box(i,101+i if i in supports else 201+i) for i in range(4)]
        admitted=[raw[i] for i in supports]
        for now in (0.,.1,.2):sequence.track_store.observe(raw,now)
        for i in supports:sequence.track_store.bind(101+i,('load',2),i+1)
        for i in set(range(4))-set(supports):
            if owner is not None:
                sequence.track_store.bind(201+i,owner,i+1)
                sequence.track_store.closed.add(owner)
            sequence._track_rejections[201+i]=reason
        return sequence,raw,admitted

    def review(self,s,raw,admitted):
        for now in (.3,.35,.4):
            result=s._recover_excluded_near_prediction(raw,admitted,s.tracker,now)
        return result

    def test_three_supports_offer_unique_old_box_without_inventing_action(self):
        s,raw,admitted=self.make()
        state=s.tracker.slots[3]
        result=self.review(s,raw,admitted)
        self.assertEqual([o['track_id'] for o in result],[101,102,103,204])
        self.assertIs(s.tracker.slots[3],state)
        self.assertEqual(s.tracker.byte_track_ids,[101,102,103,None])
        self.assertEqual(s.track_store.owner(204),('load',2))
        self.assertFalse(s.tracker.events)
        self.assertFalse(s.track_store.tracks[204]['events'])
        self.assertEqual(s.track_store.archived_segments[204][0]['owner'],('load',1))

    def test_ordinary_association_can_bind_the_admitted_box(self):
        s,raw,admitted=self.make()
        accepted=self.review(s,raw,admitted)
        s.tracker.update(accepted,.4,roi_contour=ROI)
        self.assertEqual(s.tracker.byte_track_ids[3],204)

    def test_sequence_filters_old_id_then_recovers_it_through_prediction(self):
        s,raw,_=self.make()
        s._arm(.2)
        for now in (.3,.35,.4):result=s.update(raw,now)
        self.assertEqual(s.tracker.byte_track_ids[3],204)
        self.assertTrue(any(e['type']=='excluded_box_admitted_near_prediction'
                            for e in result['new_group_events']))

    def test_two_supports_recover_only_one_real_box_at_a_time(self):
        s,raw,admitted=self.make(supports=(0,2))
        result=self.review(s,raw,admitted)
        self.assertEqual(len(result),3)
        self.assertEqual(sum(s.track_store.owner(tid)==('load',2) for tid in (202,204)),1)

    def test_stable_unnumbered_two_point_preview_can_supply_third_support(self):
        s,raw,admitted=self.make(supports=(0,2))
        t=s.tracker;t.points=None;t.start_incremental_entry(40.)
        t._entry_points=[REFERENCE[i].copy() for i in (0,2)]
        t._entry_track_ids=[101,103]
        t.two_point_hand_contact=SimpleNamespace(pair=(101,103),reference_roles=(0,2,1,3),
            prediction=SimpleNamespace(layout=REFERENCE[[0,2,1,3]],measured_at=.29))
        result=self.review(s,raw,admitted)
        self.assertEqual(len(result),3)
        self.assertIsNone(s._group_events[-1]['slot_id'])

    def test_multiple_competing_boxes_do_not_pick_one_by_confidence(self):
        s,raw,admitted=self.make()
        shifted=REFERENCE.copy();shifted[3]+=[4,3]
        extra=box(3,304,shifted);s.track_store.observe([extra],.21)
        s.track_store.bind(304,('load',1),4)
        s._track_rejections[304]='previous_group_track'
        self.assertEqual(self.review(s,[*raw,extra],admitted),admitted)

    def test_unused_fresh_box_gets_original_path_before_excluded_box(self):
        s,raw,admitted=self.make()
        fresh=box(3,304);s.track_store.observe([fresh],.21)
        self.assertEqual(self.review(s,[*raw,fresh],[*admitted,fresh]),[*admitted,fresh])

    def test_soft_excluded_unowned_history_is_not_imported(self):
        s,raw,admitted=self.make(owner=None,reason='new_track_outside_entry_region')
        record=s.track_store.tracks[204]
        record['events']=[dict(action='load',confirmed_at=.1,slot_id=4)]
        self.review(s,raw,admitted)
        self.assertFalse(s.track_store.tracks[204]['events'])
        self.assertEqual(len(s.track_store.archived_segments[204][0]['events']),1)

    def test_other_open_group_and_hard_exclusion_are_not_reused(self):
        for kind in ('open_owner','mapping','upper_right','outside_roi'):
            with self.subTest(kind=kind):
                s,raw,admitted=self.make()
                if kind=='open_owner':s.track_store.closed.clear()
                elif kind=='mapping':s._outside_mapping_quarantine_track_ids.add(204)
                elif kind=='upper_right':s.tracker.phase='unload';s._in_unload_entry_upper_right_band=lambda p:True
                else:raw[-1]=box(3,204,REFERENCE+[400,0])
                self.assertEqual(self.review(s,raw,admitted),admitted)

    def test_no_steady_support_or_contact_occlusion_keeps_candidate_excluded(self):
        for kind in ('disabled','moving','hand','lost','completed'):
            with self.subTest(kind=kind):
                s,raw,admitted=self.make()
                if kind=='disabled':s._observations_enabled=False
                elif kind=='moving':s.state='exiting'
                elif kind=='hand':s._hands=[dict(class_name='hand',xyxy=raw[-1]['xyxy'])]
                elif kind=='lost':s.tracker.identity_lost=True
                else:s.tracker.events=[dict(slot_id=4,expected_action=True,action='load')]
                self.assertEqual(self.review(s,raw,admitted),admitted)

    def test_real_slot_and_unverified_preview_are_not_replaced(self):
        s,raw,admitted=self.make()
        s.tracker.slots[3].geometry_inferred=False
        self.assertEqual(self.review(s,raw,admitted),admitted)

    def test_candidate_motion_restarts_stability_confirmation(self):
        s,raw,admitted=self.make()
        for now,offset in ((.3,0),(.35,10),(.4,0)):
            layout=REFERENCE.copy();layout[3]+=[offset,0]
            moving=[*raw[:3],box(3,204,layout)]
            self.assertEqual(s._recover_excluded_near_prediction(moving,admitted,s.tracker,now),admitted)


if __name__=='__main__':unittest.main()
