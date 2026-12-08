import unittest

import numpy as np

from industrial_inspection.tools.slot_stopped_group_selection import select_stopped_group, StoppedGroupReview
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, box
from industrial_inspection.tools.test_slot_template_reuse import ROI
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering


class StoppedSelectionTests(unittest.TestCase):
    def select(self,objects):
        return select_stopped_group(REFERENCE,objects,pose_gate=60,fit_ratio=.1)

    def test_real_quartet_does_not_depend_on_old_new_labels(self):
        objects=[box(i,100+i) for i in range(4)]
        first,_=self.select(objects)
        for o in objects:o.update(owner=('unload',1),isolated=True)
        second,_=self.select(list(reversed(objects)))
        self.assertEqual([o['track_id'] for o in first.observations],[100,101,102,103])
        self.assertEqual(first.observations,second.observations)

    def test_wrong_ordinary_box_is_not_required(self):
        objects=[box(i,100+i) for i in range(4)]+[box(0,999,REFERENCE+[170,0])]
        result,_=self.select(objects)
        self.assertEqual([o['track_id'] for o in result.observations],[100,101,102,103])

    def test_three_real_slots_determine_missing_corner_without_virtual_support(self):
        for missing in range(4):
            with self.subTest(missing=missing):
                result,_=self.select([box(i,100+i) for i in range(4) if i!=missing])
                self.assertEqual(result.measured,set(range(4))-{missing})
                self.assertTrue(np.allclose(result.layout,REFERENCE))

    def test_shape_matching_cannot_claim_a_distant_old_carrier(self):
        result,_=self.select([box(i,100+i,REFERENCE+[180,0]) for i in range(4)])
        self.assertIsNone(result)

    def test_competing_groups_wait_instead_of_picking_by_id(self):
        alternate=REFERENCE.copy();alternate[3]+=[1,1]
        result,info=self.select([*[box(i,100+i) for i in range(3)],box(3,103),box(3,999,alternate)])
        self.assertIsNone(result)
        self.assertEqual(info['status'],'ambiguous_template_groups')

    def test_mixed_fourth_observation_cannot_override_clean_triangle(self):
        shifted=REFERENCE.copy();shifted[3]+=[-20,-40]
        result,_=self.select([box(i,100+i) for i in range(3)]+[box(3,999,shifted)])
        self.assertIsNotNone(result)
        self.assertIsNone(result.observations[3])
        self.assertEqual({o['track_id'] for o in result.observations if o},{100,101,102})

    def test_stationarity_accumulates_across_a_bytetrack_id_change(self):
        review=StoppedGroupReview()
        for now,offset in ((.0,0),(.1,1000),(.2,2000)):
            result=review.update(REFERENCE,[box(i,100+i+offset) for i in range(4)],now,
                pose_gate=60,fit_ratio=.1,stable_seconds=.2,minimum_frames=2,stability_ratio=.1)
        self.assertIsNotNone(result)
        self.assertEqual(review.frames,3)

    def test_two_points_do_not_create_a_confirmed_group(self):
        result,_=self.select([box(0,100),box(2,102)])
        self.assertIsNone(result)

    def test_perspective_triangle_rejects_old_box_at_another_corner(self):
        calibration=SlotPerspectiveNumbering(dict(image_size=[640,480],
            unload_to_load_clockwise_degrees=-31.8,
            homography=[[1.0655562673,.3923184439,-418.7393959],
                        [-.7574455088,2.6410928924,20.2616674],
                        [.0000101194,.00022108,1.]]),(640,480))
        reference=np.array([[399.325,214.555],[433.3,271.6],[512.32,236.745],[553.52,292.14]])
        points=np.array([[409.126,234.458],[465.573,301.099],[514.905,248.638],[515.,205.5]])
        objects=[box(i,tid,points) for i,tid in enumerate((119,123,122,76))]
        result,_=select_stopped_group(reference,objects,pose_gate=60,fit_ratio=.1,calibration=calibration)
        self.assertIsNotNone(result)
        self.assertEqual([None if o is None else o['track_id'] for o in result.observations],
                         [119,123,122,None])

    def test_group_center_keeps_boundary_slots_but_rejects_exit_side_mixture(self):
        calibration=SlotPerspectiveNumbering(dict(image_size=[640,480],
            unload_to_load_clockwise_degrees=-31.8,
            homography=[[1.0655562673,.3923184439,-418.7393959],
                        [-.7574455088,2.6410928924,20.2616674],
                        [.0000101194,.00022108,1.]]),(640,480))
        reference=np.array([[413.715,211.22],[411.49,256.49],[519.58,243.465],[527.65,292.285]])
        points=np.array([[419.464,228.971],[456.,292.5],[535.448,258.411],[500.672,200.026]])
        objects=[box(i,tid,points) for i,tid in enumerate((307,311,308,253))]
        roi=np.array([[279.,144.],[628.,228.],[633.,384.],[300.,318.]],np.float32)
        sequence=RoiGroupSequence(SlotGroupTracker(),roi,exit_direction=(0,-1))
        result,_=select_stopped_group(reference,objects,pose_gate=60,fit_ratio=.1,
            calibration=calibration,operation_progress=sequence._entry_progress,entry_fraction=.6)
        self.assertIsNotNone(result)
        self.assertEqual([None if o is None else o['track_id'] for o in result.observations],
                         [307,311,308,None])


class StoppedEntryIntegrationTests(unittest.TestCase):
    def make(self,missing=None):
        t=SlotGroupTracker(group_id=2,phase='unload',initialization_frames=2,
                           geometry_initialization_seconds=.1,unload_entry_numbering_seconds=.1)
        t.start_incremental_entry(40.)
        t._s4_reference_layouts=((1,REFERENCE.copy()),)
        s=RoiGroupSequence(t,ROI,stopped_group_selection_enabled=True,entry_stability_ratio=.1)
        s.state='entering';s._hands=[]
        raw=[box(i,100+i) for i in range(4) if i!=missing]
        for now in (0.,.1,.2):s.track_store.observe(raw,now)
        for obj in raw:
            s.track_store.bind(obj['track_id'],('unload',1),None)
            s._transition_quarantine_track_ids.add(obj['track_id'])
            s._outside_mapping_quarantine_track_ids.add(obj['track_id'])
        s.track_store.closed.add(('unload',1))
        return s,raw

    def test_old_owner_and_isolation_cannot_hide_real_group_members(self):
        s,raw=self.make()
        first,_=s._entry_objects(raw,.3)
        self.assertEqual(first,[])
        self.assertEqual(s.track_store.owner(100),('unload',1))
        s._entry_objects(raw,.35)
        admitted,_=s._entry_objects(raw,.4)
        self.assertEqual(s.tracker.byte_track_ids,[100,101,102,103])
        self.assertEqual(len(admitted),4)
        self.assertEqual(s.track_store.owner(100),('unload',2))
        self.assertFalse(s._outside_mapping_quarantine_track_ids)
        self.assertFalse(s.tracker.events)

    def test_missing_role_is_selected_before_prediction(self):
        for missing in range(4):
            with self.subTest(missing=missing):
                s,raw=self.make(missing)
                for now in (.3,.35,.4):s._entry_objects(raw,now)
                self.assertEqual(s.tracker.initialization['inferred_slot_ids'],[missing+1])
                self.assertEqual(s.tracker._hand_contact_index(),missing)
                self.assertTrue(np.allclose(s.tracker.points,REFERENCE))
                s.tracker.load_hand_contact_enabled=True
                x,y=REFERENCE[missing]
                self.assertTrue(s.tracker._hand_contact(missing,[dict(
                    class_name='hand',confidence=.95,xyxy=[x-8,y-8,x+8,y+8])]))
                self.assertFalse(s.tracker._is_hand_contact_slot((missing+1)%4))

    def test_confirmed_group_cannot_be_reselected(self):
        s,raw=self.make()
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        before=s.tracker.points.copy()
        s._select_stopped_entry_group([box(i,200+i,REFERENCE+[20,0]) for i in range(4)],s.tracker,.5)
        self.assertTrue(np.array_equal(s.tracker.points,before))
        self.assertEqual(s.tracker.byte_track_ids,[100,101,102,103])

    def test_wrong_temporary_member_does_not_become_mandatory(self):
        s,raw=self.make()
        wrong=box(0,999,REFERENCE+[170,0]);s.track_store.observe([wrong],.21)
        s.tracker.update([wrong,*raw[1:3]],.21,observations_enabled=False,roi_contour=ROI)
        for now in (.3,.35,.4):s._entry_objects([wrong,*raw],now)
        self.assertEqual(s.tracker.byte_track_ids,[100,101,102,103])
        self.assertNotIn(999,s.tracker.byte_track_ids)

    def test_phase_close_is_still_required_before_ownership_commit(self):
        s,raw=self.make();s.track_store.closed.clear()
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        self.assertIsNone(s.tracker.points)
        self.assertEqual(s._stopped_group_diagnostic['status'],'waiting_for_old_group_close')

    def test_already_correct_candidates_keep_their_state_and_contact(self):
        s,raw=self.make()
        s.tracker._entry_track_ids=[100,101,102,103]
        for obj in raw:s.track_store.tracks[obj['track_id']]['owner']=('unload',2)
        slot=s.tracker.slots[0]
        slot.confirmed='filled';slot.evidence_time=.2
        slot.load_contact_count=1
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        self.assertIsNone(s.tracker.points)
        self.assertIs(s.tracker.slots[0],slot)
        self.assertEqual(slot.confirmed,'filled')
        self.assertEqual(slot.load_contact_count,1)
        self.assertEqual(s._stopped_group_diagnostic['status'],'existing_members_verified')

    def test_unavailable_phase_pose_does_not_block_existing_initialization(self):
        s,_=self.make()
        raw=[box(i,200+i,REFERENCE+[50,50]) for i in range(4)]
        self.assertIsNone(s._select_stopped_entry_group(raw,s.tracker,.3))
        self.assertEqual(s._stopped_group_diagnostic['status'],'existing_initialization_path')

    def test_current_segment_baseline_survives_membership_repair(self):
        s,raw=self.make()
        for obj in raw:s.track_store.tracks[obj['track_id']]['owner']=None
        s.tracker._entry_track_ids=[999]
        slot=s.track_store.tracks[100]['state']
        slot.confirmed='filled';slot.evidence_time=.2;slot.confirmation_source='yolo'
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        self.assertEqual(s.tracker.slots[0].confirmed,'filled')
        self.assertEqual(s.tracker.slots[0].evidence_time,.2)
        self.assertIsNot(s.tracker.slots[0],slot)

    def test_additional_real_support_uses_existing_numbering_path(self):
        s,raw=self.make()
        for obj in raw:s.track_store.tracks[obj['track_id']]['owner']=None
        s.tracker._entry_track_ids=[100,102]
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        self.assertIsNone(s.tracker.points)
        self.assertEqual(s._stopped_group_diagnostic['status'],'existing_members_verified')

    def test_existing_temporary_ids_cannot_bypass_unclosed_owner(self):
        s,raw=self.make();s.track_store.closed.clear()
        s.tracker._entry_track_ids=[100,101,102,103]
        for now in (.3,.35,.4):s._entry_objects(raw,now)
        self.assertEqual(s._stopped_group_diagnostic['status'],'waiting_for_old_group_close')
        self.assertIsNone(s.tracker.points)

    def test_missing_support_or_disabled_observation_breaks_stop_window(self):
        for disabled in (False,True):
            with self.subTest(disabled=disabled):
                s,raw=self.make()
                s._select_stopped_entry_group(raw,s.tracker,.3)
                s._observations_enabled=not disabled
                s._select_stopped_entry_group(raw if disabled else raw[:2],s.tracker,.35)
                s._observations_enabled=True
                s._select_stopped_entry_group(raw,s.tracker,.4)
                self.assertIsNone(s.tracker.points)
                self.assertEqual(s._stopped_group_diagnostic['variants'][0]['stable_frames'],1)


if __name__=='__main__':unittest.main()
