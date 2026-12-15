"""Known formal identities can locate missing slots without renumbering them."""
import unittest
import numpy as np

from industrial_inspection.tools.slot_formal_template_prediction import FormalLoadTemplatePrediction
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class GeometryTests(unittest.TestCase):
    def observations(self, indices=(0, 1), shift=(8., 4.)):
        return {i: dict(track_id=i+1, center=CENTERS[i]+shift) for i in indices}

    def test_two_known_anchors_predict_fixed_roles_without_mutating_template(self):
        prediction = FormalLoadTemplatePrediction(CENTERS)
        prediction.update(self.observations(), {2,3}, 0., enabled=True)
        np.testing.assert_allclose(prediction.targets[3], CENTERS[3]+[8,4])
        np.testing.assert_array_equal(prediction.reference, CENTERS)
        self.assertEqual(prediction.diagnostic['support_slot_ids'], [1,2])

    def test_one_anchor_holds_briefly_then_stops_prediction(self):
        p = FormalLoadTemplatePrediction(CENTERS)
        p.update(self.observations(), {3}, 0., enabled=True)
        p.update(self.observations((0,)), {3}, .2, enabled=True)
        self.assertIn(3, p.targets)
        p.update({}, {3}, .31, enabled=True)
        self.assertFalse(p.targets)

    def test_contradictory_motion_or_disabled_observations_clear_cached_prediction(self):
        for enabled, shift in ((True, (100.,0.)), (False,(0.,0.))):
            with self.subTest(enabled=enabled):
                p = FormalLoadTemplatePrediction(CENTERS)
                p.update(self.observations(), {3}, 0., enabled=True)
                p.update(self.observations(shift=shift), {3}, .1, enabled=enabled)
                self.assertFalse(p.targets)


class ContactTests(unittest.TestCase):
    def make(self):
        t = SlotGroupTracker(CENTERS, phase='load', minimum_frames=4, confirm_seconds=0,
            load_hand_contact_seconds=0, load_hand_contact_min_frames=2,
            visual_reversal_review_seconds=0)
        t.byte_track_ids = [1,2,3,4]
        for now in (0.,.05,.1,.15):
            t.update(self.objects(), now)
        return t

    def objects(self, indices=(1,2,3,4), full=False):
        return [detection(i, 'filled' if full and i==4 else 'empty', track_id=i) for i in indices]

    def hand(self):
        return dict(class_name='hand', confidence=.95, xyxy=[180.,180.,220.,220.])

    def test_real_box_contact_does_not_gain_template_inference(self):
        t = self.make()
        for now in (.2,.25):
            t.update(self.objects()+[self.hand()], now)
        self.assertIsNone(t.slots[3].prediction_contact)
        self.assertFalse(t.slots[3].load_contact_pending)

    def test_two_anchors_enable_missing_real_slot_contact_and_visual_backfill(self):
        t = self.make()
        reference, ids = t.canonical_points.copy(), t.byte_track_ids.copy()
        for now in (.2,.25):
            t.update(self.objects((1,3))+[self.hand()], now)
        evidence = t.slots[3].prediction_contact
        self.assertIsNotNone(evidence)
        self.assertTrue(evidence.pending)
        self.assertTrue(evidence.formal_template_source)
        self.assertEqual(t.initialization['inferred_slot_ids'], [])
        for now in (.3,.35):
            t.update(self.objects((1,3)), now)
        results=[]
        for now in (.4,.45):
            results += t.update(self.objects(full=True), now)['new_events']
        event, = [e for e in results if e['slot_id']==4 and e['action']=='load']
        self.assertAlmostEqual(event['time_upper'], .3)
        self.assertAlmostEqual(event['hand_contact_since'], .2)
        self.assertAlmostEqual(event['visual_time_upper'], .4)
        np.testing.assert_array_equal(t.canonical_points, reference)
        self.assertEqual(t.byte_track_ids, ids)

    def test_prediction_loss_does_not_mean_hand_release_or_add_contact_frames(self):
        t = self.make()
        for now in (.2,.25):
            t.update(self.objects((1,3))+[self.hand()], now)
        frames = t.slots[3].prediction_contact.frames
        t.update([], .6)
        evidence = t.slots[3].prediction_contact
        self.assertEqual(evidence.frames, frames)
        self.assertIsNone(evidence.released_at)

    def test_template_contact_respects_contact_switch_and_trajectory_rejection(self):
        for disabled in ('contact_switch', 'trajectory'):
            with self.subTest(disabled=disabled):
                t = self.make()
                if disabled == 'contact_switch':
                    t.load_hand_contact_enabled = False
                else:
                    t.load_trajectory.blocks_inference = lambda slot_id: slot_id == 4
                for now in (.2,.25):
                    t.update(self.objects((1,3))+[self.hand()], now)
                self.assertIsNone(t.slots[3].prediction_contact)

    def test_missing_s2_uses_same_geometry_and_visual_confirmation_as_s4(self):
        t = self.make()
        hand = dict(class_name='hand', confidence=.95, xyxy=[180.,80.,220.,120.])
        for now in (.2,.25):
            t.update(self.objects((1,3))+[hand], now)
        self.assertTrue(t.slots[1].prediction_contact.pending)
        self.assertIsNone(t.slots[3].prediction_contact)
        for now in (.3,.35):
            t.update(self.objects((1,3)), now)
        objects = self.objects()
        objects[1].update(class_name='wafer_slot_filled', class_id=4)
        events=[]
        for now in (.4,.45):
            events += t.update(objects, now)['new_events']
        event, = [e for e in events if e['slot_id']==2]
        self.assertEqual(event['action'], 'load')
        self.assertAlmostEqual(event['time_upper'], .3)


if __name__ == '__main__':
    unittest.main()
