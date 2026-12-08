"""New slot IDs must agree with the carrier pose retained by real peer IDs."""
import unittest
import numpy as np
from types import SimpleNamespace
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker


class RecoveryCarrierPoseTests(unittest.TestCase):
    def make(self):
        points = np.array([[100,100],[200,100],[100,200],[200,200]], dtype=float)
        tracker = SlotGroupTracker(points)
        tracker._region_formal_numbering = True
        tracker._recovery_reference_points = points.copy()
        tracker.byte_track_ids = [1,2,3,4]
        tracker.reference_points[0] = [70,70]
        return tracker

    def candidates(self, tracker, center, local=False):
        return [dict(center=np.array(center,dtype=float),track_id=9,conflict=False),
                dict(center=tracker.canonical_points[2].copy(),track_id=3,conflict=False,
                     detection_source='local_crop' if local else 'main'),
                dict(center=tracker.canonical_points[3].copy(),track_id=4,conflict=False)]

    def test_departing_box_near_drifted_point_cannot_replace_missing_slot(self):
        tracker = self.make()
        self.assertNotIn(0,tracker._associate(self.candidates(tracker,[55,55]),40))

    def test_new_id_in_current_carrier_pose_can_recover(self):
        tracker = self.make()
        self.assertEqual(tracker._associate(self.candidates(tracker,[90,90]),40)[0],0)

    def test_carrier_pose_recovers_real_slot_outside_drifted_box_gate(self):
        tracker = self.make()
        tracker.reference_points[0] = [55,55]
        self.assertEqual(tracker._associate(self.candidates(tracker,[100,100]),40)[0],0)

    def test_pose_cannot_override_existing_other_slot_ownership(self):
        tracker = self.make()
        tracker.track_store = SimpleNamespace(tracks={9:dict(owner=(tracker.phase,tracker.group_id),slot_id=2)})
        self.assertNotIn(0,tracker._associate(self.candidates(tracker,[100,100]),40))

    def test_group_translation_is_supported(self):
        tracker = self.make()
        tracker.reference_points += [25,0]
        candidates = self.candidates(tracker,[115,90])
        for candidate in candidates[1:]:candidate['center'] += [25,0]
        self.assertEqual(tracker._associate(candidates,40)[0],0)

    def test_local_crop_does_not_supply_missing_second_pose_anchor(self):
        tracker = self.make()
        self.assertEqual(tracker._associate(self.candidates(tracker,[55,55],local=True),40)[0],0)

    def test_retained_id_is_not_rejected_by_new_id_review(self):
        tracker = self.make()
        candidates = self.candidates(tracker,[55,55])
        candidates[0]['track_id'] = 1
        self.assertEqual(tracker._associate(candidates,40)[0],0)

    def test_g1_pose_refresh_requires_first_confirmed_unload(self):
        tracker = self.make()
        sequence = RoiGroupSequence(tracker,np.array([[0,0],[300,0],[300,300],[0,300]],dtype=float))
        sequence._g1_waiting_event = True
        original = tracker._recovery_reference_points.copy()
        tracker.points += [10,0]
        sequence._release_initial_g1_event_gate(dict(new_events=[]))
        np.testing.assert_allclose(tracker._recovery_reference_points,original)
        tracker.events = [dict(slot_id=1,action='unload',expected_action=True,confirmed_at=1.)]
        sequence._release_initial_g1_event_gate(dict(new_events=[]))
        np.testing.assert_allclose(tracker._recovery_reference_points,tracker.points)

    def test_new_group_does_not_inherit_previous_carrier_pose(self):
        tracker = self.make()
        tracker._recovery_pose_rejections.add((0,9))
        tracker.reset_group(2)
        self.assertIsNone(tracker._recovery_reference_points)
        self.assertEqual(tracker._recovery_pose_rejections,set())

    def test_missing_peer_does_not_bypass_previous_pose_rejection(self):
        tracker = self.make()
        candidates = self.candidates(tracker,[55,55])
        self.assertNotIn(0,tracker._associate(candidates,40))
        self.assertNotIn(0,tracker._associate(candidates[:1]+candidates[2:],40))
        self.assertEqual(tracker._associate(self.candidates(tracker,[90,90]),40)[0],0)


if __name__ == '__main__':unittest.main()
