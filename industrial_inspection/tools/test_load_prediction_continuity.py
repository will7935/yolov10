import unittest
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class LoadPredictionContinuityTests(unittest.TestCase):
    def make(self, origin=True):
        t=SlotGroupTracker(CENTERS,phase='load',minimum_frames=2,confirm_seconds=0,
            load_hand_contact_seconds=0,load_hand_contact_min_frames=2)
        t.slots[3].three_point_prediction_origin=origin
        t.slots[3].geometry_inferred=origin
        t.initialization['inferred_slot_ids']=[4] if origin else []
        t._load_verified_empty_slots.add(4)
        return t

    def objects(self, shift=(0.,0.), s4=None):
        points=CENTERS+shift
        objects=[detection(i,'empty',points,track_id=i) for i in (1,2,3)]
        if s4 is not None:
            points=points.copy();points[3]+=s4
            objects.append(detection(4,'empty',points,track_id=4))
        return objects

    def test_real_recovery_keeps_prediction_origin_and_refreshes_after_new_gap(self):
        t=self.make()
        t.update(self.objects(s4=(0,0)),0.)
        self.assertFalse(t.slots[3].geometry_inferred)
        self.assertTrue(t.slots[3].three_point_prediction_origin)
        result=t.update(self.objects((8.,4.)),.1)
        np.testing.assert_allclose(result['slots'][3]['center_xy'],CENTERS[3]+[8,4],atol=.01)
        self.assertEqual(result['slots'][3]['last_valid_box_source'],'three_point_geometry')
        self.assertIsNone(t._formal_template_target(3))

    def test_off_template_detection_does_not_replace_contact_geometry(self):
        t=self.make();t._point_tracking_gate=40.
        for now in (0.,.1,.2):t.update(self.objects(s4=(0.,25.)),now)
        self.assertEqual(t.byte_track_ids[3],4)
        np.testing.assert_allclose(t._load_s4_geometry['center'],CENTERS[3],atol=.01)
        self.assertIsNone(t.slots[3].last_valid_center_xy)

    def test_unassigned_position_cache_uses_same_geometry_review(self):
        t=self.make();t.update(self.objects(),0.)
        obj=detection(4,'empty',CENTERS+[0.,25.],track_id=90)
        self.assertFalse(t._remember_formal_s4_detection(t.slots[3],3,obj,.1,source='unassigned_detection'))
        self.assertEqual(t.slots[3].last_valid_box_source,'three_point_geometry')

    def test_two_supports_do_not_override_original_inferred_slot_geometry(self):
        t=self.make();t.update(self.objects(),0.)
        t.update(self.objects((20.,0.))[:2],.1)
        self.assertEqual(t._load_s4_geometry['at'],0.)
        self.assertEqual(t._formal_load_template.measured_at,.1)
        self.assertIsNone(t._formal_template_target(3))
        self.assertEqual(t.slots[3].last_valid_box_source,'three_point_geometry')

    def test_original_real_slot_is_not_given_prediction_origin(self):
        t=self.make(origin=False);t.update(self.objects(s4=(0,0)),0.)
        self.assertIsNone(t._load_s4_geometry)
        self.assertFalse(t.slots[3].three_point_prediction_origin)

    def test_converted_prediction_box_overlap_can_keep_operation_inference(self):
        t=self.make()
        for now in (0.,.1):t.update(self.objects(s4=(0,0)),now)
        x,y=CENTERS[3]
        hand=dict(class_name='hand',confidence=.95,xyxy=[x+1,y-10,x+18,y+10])
        for now in (.2,.3):t.update(self.objects()+[hand],now)
        self.assertTrue(t.slots[3].load_contact_pending)
        self.assertTrue(t.slots[3].load_contact_can_infer)
        self.assertFalse(t._formal_template_contact_mode(3))
        if t.slots[3].prediction_contact is not None:
            self.assertFalse(t.slots[3].prediction_contact.formal_template_source)

    def test_converted_non_s4_prediction_uses_same_overlap_policy(self):
        t=self.make(origin=False)
        t.initialization['inferred_slot_ids']=[2]
        t.slots[1].three_point_prediction_origin=True
        t._load_verified_empty_slots.add(2)
        for now in (0.,.1):t.update(self.objects(s4=(0,0)),now)
        x,y=CENTERS[1]
        hand=dict(class_name='hand',confidence=.95,xyxy=[x+1,y-10,x+18,y+10])
        support=[o for o in self.objects(s4=(0,0)) if o['track_id']!=2]
        for now in (.2,.3):t.update(support+[hand],now)
        self.assertTrue(t.slots[1].load_contact_pending)
        self.assertTrue(t.slots[1].load_contact_can_infer)
        self.assertFalse(t._formal_template_contact_mode(1))


if __name__=='__main__':unittest.main()
