import unittest
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS


class S4ContactTimeBackfillTests(unittest.TestCase):
    def make(self, origin=True, baseline='empty'):
        tracker=SlotGroupTracker(CENTERS,phase='load',minimum_frames=2,
            load_hand_contact_seconds=0,load_hand_contact_min_frames=2)
        slot=tracker.slots[3]
        slot.three_point_prediction_origin=origin
        slot.confirmed=baseline
        slot.confirmation_source='previous_unload_yolo'
        tracker._record_prediction_contact(slot,0.,True,True)
        tracker._record_prediction_contact(slot,.05,True,True)
        return tracker,slot

    def verify(self,t,s,event=True):
        s.confirmed=s.observation='filled'
        e=(dict(slot_id=4,action='load',time_lower=0.,time_upper=2.,confirmed_at=2.1,
                **{'from':'empty','to':'filled'}) if event else None)
        return t._verify_prediction_contact(s,'filled','empty',0.,e,2.1)

    def test_visual_confirmation_backfills_release_but_preserves_confirmation(self):
        t,s=self.make()
        t._record_prediction_contact(s,.1,False,False)
        t._record_prediction_contact(s,.15,False,False)
        e,diag=self.verify(t,s)
        self.assertEqual(e['time_upper'],.1)
        self.assertEqual(e['visual_time_upper'],2.)
        self.assertEqual(e['confirmed_at'],2.1)

    def test_single_frame_hand_gap_is_not_frozen_as_release(self):
        t,s=self.make()
        t._record_prediction_contact(s,.1,False,False)
        t._record_prediction_contact(s,.15,True,True)
        self.assertIsNone(s.prediction_contact.confirmed_release_at)
        for now in (.2,.25):t._record_prediction_contact(s,now,False,False)
        self.assertEqual(self.verify(t,s)[0]['time_upper'],.2)

    def test_later_hand_pass_does_not_replace_confirmed_release(self):
        t,s=self.make()
        for now in (.1,.15):t._record_prediction_contact(s,now,False,False)
        t._record_prediction_contact(s,1.,True,True)
        self.assertEqual(self.verify(t,s)[0]['time_upper'],.1)

    def test_missing_box_cannot_confirm_hand_release(self):
        t,s=self.make()
        t._record_prediction_contact(s,.1,False,False)
        t._record_prediction_contact(s,.15,False,None)
        e,_=self.verify(t,s)
        self.assertEqual(e['time_upper'],2.)

    def test_widely_separated_no_hand_frames_are_not_consecutive(self):
        t,s=self.make()
        for now in (.1,1.):t._record_prediction_contact(s,now,False,False)
        self.assertIsNone(s.prediction_contact.confirmed_release_at)

    def test_real_or_unknown_baseline_slot_is_not_opted_in(self):
        for origin,baseline in ((False,'empty'),(True,'unknown'),(True,'filled')):
            with self.subTest(origin=origin,baseline=baseline):
                t,s=self.make(origin,baseline)
                self.assertFalse(s.prediction_contact.load_time_backfill)

    def test_contact_does_not_create_load_event_without_visual_transition(self):
        t,s=self.make()
        for now in (.1,.15):t._record_prediction_contact(s,now,False,False)
        self.assertIsNone(self.verify(t,s,event=False)[0])


if __name__=='__main__':unittest.main()
