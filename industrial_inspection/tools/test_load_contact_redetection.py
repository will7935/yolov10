"""Auxiliary hands must earn normal contact frames within a primary-opened window."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from industrial_inspection.tools.slot_load_contact_redetection import LoadContactHandRedetection
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class LoadContactRedetectionTests(unittest.TestCase):
    def setup_target(self, target=4, score=.95):
        tracker = SlotGroupTracker(CENTERS, phase='load', confirm_seconds=0., minimum_frames=2,
            load_hand_contact_seconds=0., load_hand_contact_competing_slot_enabled=False)
        tracker.initialization['inferred_slot_ids'] = [target]
        tracker.slots[target-1].geometry_inferred = True
        tracker.slots[target-1].state = tracker.slots[target-1].confirmed = 'empty'
        tracker._load_verified_empty_slots = {target}
        tracker._load_numbering_reference = CENTERS.copy()
        model = Mock(names={0:'hand',1:'wafer_slot_filled'})
        model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(
            cls=np.array([0,1]), conf=np.array([score,.99]),
            xyxy=np.array([[75.,55.,105.,85.],[60.,40.,120.,100.]])))]
        loader = Mock(return_value=model)
        recheck = LoadContactHandRedetection(loader, .1)
        image = np.zeros((300,300,3),dtype=np.uint8)
        tracker.load_hand_contact_resolver = lambda *a: recheck.resolve(image,*a)
        support = [detection(i,'empty',track_id=i) for i in (1,2,3,4) if i!=target]
        tracker.update(support,0.)
        x,y=CENTERS[target-1]
        hand=dict(class_name='hand',confidence=.95,xyxy=[x-15,y-15,x+15,y+15])
        return tracker,recheck,loader,model,support,hand

    def test_missing_second_frame_is_recovered_for_s2_and_s4(self):
        for target in (2,4):
            with self.subTest(target=target):
                tracker,recheck,loader,model,support,hand=self.setup_target(target)
                first=tracker.update(support+[hand],.1)
                self.assertEqual(first['slots'][target-1]['load_contact_count'],1)
                loader.assert_not_called()
                second=tracker.update(support,.15)
                slot=second['slots'][target-1]
                self.assertEqual(slot['load_contact_count'],2)
                self.assertTrue(slot['load_contact_pending'])
                self.assertEqual(model.predict.call_count,1)
                self.assertEqual(model.predict.call_args.args[0].shape[:2],(140,180))
                self.assertEqual(len(recheck.attempts[0]['hands']),1)
                self.assertTrue(recheck.attempts[0]['contact_accepted'])
                tracker.update(support,.2)
                self.assertEqual(model.predict.call_count,1)

    def test_primary_second_frame_needs_no_model_and_counts_once(self):
        tracker,recheck,loader,model,support,hand=self.setup_target()
        tracker.update(support+[hand],.1)
        slot=tracker.update(support+[hand],.15)['slots'][3]
        self.assertEqual(slot['load_contact_count'],2)
        loader.assert_not_called()

    def test_duplicate_auxiliary_boxes_still_count_one_frame(self):
        tracker,recheck,loader,model,support,hand=self.setup_target()
        tracker.update(support+[hand],.1)
        boxes=model.predict.return_value[0].boxes
        boxes.cls=np.array([0,0])
        boxes.conf=np.array([.95,.9])
        boxes.xyxy=np.array([[75.,55.,105.,85.]]*2)
        result=tracker.update(support,.15)
        self.assertEqual(result['slots'][3]['load_contact_count'],2)

    def test_contact_after_a_gap_does_not_extend_an_active_window(self):
        tracker,recheck,loader,model,support,hand=self.setup_target(score=.05)
        tracker.update(support+[hand],.1)
        tracker.update(support,.15)
        tracker.update(support+[hand],.2)
        self.assertAlmostEqual(next(iter(recheck.windows.values())),.4)
        tracker.update(support,.401)
        self.assertEqual(model.predict.call_count,1)

    def test_no_primary_contact_or_expired_window_cannot_start_inference(self):
        tracker,recheck,loader,model,support,hand=self.setup_target()
        for now in (.05,.1,.2):
            tracker.update(support,now)
        loader.assert_not_called()
        tracker.update(support+[hand],.3)
        slot=tracker.update(support,.601)['slots'][3]
        loader.assert_not_called()
        self.assertEqual(slot['load_contact_count'],0)
        self.assertFalse(slot['load_contact_pending'])

    def test_low_confidence_auxiliary_hand_cannot_supply_a_contact_frame(self):
        tracker,recheck,loader,model,support,hand=self.setup_target(score=.05)
        tracker.update(support+[hand],.1)
        slot=tracker.update(support,.15)['slots'][3]
        self.assertEqual(slot['load_contact_count'],0)
        self.assertFalse(slot['load_contact_pending'])

    def test_crop_follows_this_frames_updated_prediction(self):
        tracker,recheck,loader,model,support,hand=self.setup_target()
        tracker.update(support+[hand],.1)
        moved=[detection(i,'empty',CENTERS+[8.,4.],track_id=i) for i in (1,2,3)]
        tracker.update(moved,.15)
        box=np.array(recheck.attempts[0]['prediction_box_xyxy']).reshape(2,2)
        np.testing.assert_allclose(box.mean(0),[208.,204.],atol=.01)

    def test_other_slot_center_is_still_a_rejection(self):
        tracker,recheck,loader,model,support,hand=self.setup_target()
        tracker.update(support+[hand],.1)
        # A wide crop hand intersects S4 but also contains S2's center.
        model.predict.return_value[0].boxes.xyxy=np.array([[75.,-45.,105.,85.],[60.,40.,120.,100.]])
        result=tracker.update(support,.15)
        self.assertFalse(recheck.attempts[0]['contact_accepted'])
        self.assertEqual(result['slots'][3]['load_contact_count'],0)

    def test_noninferred_unmapped_and_unload_targets_are_ineligible(self):
        for mode in ('real','unmapped','unload','disabled'):
            tracker,recheck,loader,model,support,hand=self.setup_target()
            slot=tracker.slots[3]
            slot.temporary_contact_box_xyxy=(180.,180.,220.,220.)
            if mode=='real': tracker.initialization['inferred_slot_ids']=[]
            if mode=='unmapped': tracker._region_formal_numbering=False
            if mode=='unload': tracker.phase='unload'
            recheck.resolve(np.zeros((300,300,3),dtype=np.uint8),tracker,3,[],.1,True,mode!='disabled')
            self.assertFalse(recheck.windows)
            loader.assert_not_called()


if __name__=='__main__':
    unittest.main()
