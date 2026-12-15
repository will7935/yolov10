"""Confirmed current observations remain visible after a provisional slot is occluded."""
import unittest
import numpy as np

from industrial_inspection.tools.slot_track_display import draw_independent_track_states


class ProvisionalStatePointTests(unittest.TestCase):
    def snapshot(self):
        return dict(phase='load', group_id=1, slot_numbering_status='provisional',
            slots=[dict(byte_track_id=324,state='unknown',last_confirmed_state='filled',
                        confirmation_source='yolo')],
            track_states=[dict(byte_track_id=324,center_xy=[100.,100.],state='filled',
                               phase='load',group_id=1)])

    def draw(self, snapshot):
        frame=np.zeros((200,200,3),dtype=np.uint8)
        draw_independent_track_states(frame,snapshot,np.float32([[0,0],[199,0],[199,199],[0,199]]),radius=5)
        return frame[100,100].tolist()

    def test_confirmed_state_after_hand_leaves_is_solid_even_if_group_is_unknown(self):
        self.assertEqual(self.draw(self.snapshot()),[40,220,80])

    def test_current_occlusion_or_missing_observation_does_not_use_historical_full(self):
        s=self.snapshot()
        s['track_states'][0].update(state='unknown',last_confirmed_state='filled')
        self.assertEqual(self.draw(s),[0,0,0])

    def test_final_slots_and_hand_inferred_slots_remain_owned_by_group_drawing(self):
        for formal,source in (('final','yolo'),('provisional','hand_contact')):
            with self.subTest(formal=formal,source=source):
                s=self.snapshot();s['slot_numbering_status']=formal
                s['slots'][0]['confirmation_source']=source
                self.assertEqual(self.draw(s),[0,0,0])

    def test_quarantined_and_other_group_observations_do_not_gain_points(self):
        for change in ('quarantined','other_group','outside'):
            with self.subTest(change=change):
                s=self.snapshot()
                if change=='quarantined':s['transition_quarantine_track_ids']=[324]
                elif change=='other_group':s['track_states'][0]['group_id']=2
                else:s['track_states'][0]['center_xy']=[-10.,100.]
                self.assertEqual(self.draw(s),[0,0,0])


if __name__=='__main__':
    unittest.main()
