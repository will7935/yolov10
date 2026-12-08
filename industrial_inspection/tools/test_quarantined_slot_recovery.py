import unittest
from types import SimpleNamespace
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence

POINTS=np.array([[100,100],[100,200],[200,100],[200,200]],dtype=float)
ROI=np.array([[0,0],[300,0],[300,300],[0,300]],dtype=np.float32)


def boxes(ids=(10,20,30,40),empty=()):
    return [dict(class_name='wafer_slot_empty' if i in empty else 'wafer_slot_filled',
        confidence=.95,track_id=tid,xyxy=[x-10,y-10,x+10,y+10])
        for i,((x,y),tid) in enumerate(zip(POINTS,ids)) if tid is not None]


class QuarantinedRecoveryTests(unittest.TestCase):
    def make(self):
        t=SlotGroupTracker(POINTS,initialization_frames=2)
        t.byte_track_ids=[10,20,30,40]
        t.slots[0].last_seen=0.
        t._provisional_quarantined_track_ids={99}
        return t

    def review(self,t,obs,now=2.,enabled=True):
        t._review_quarantined_slot_recovery(obs,[],now,enabled,ROI)

    def test_unique_candidate_requires_consecutive_three_peer_support(self):
        t=self.make();obs=boxes((99,20,30,40))
        self.review(t,obs)
        self.assertEqual(t.byte_track_ids[0],10)
        self.review(t,obs,2.1)
        self.assertEqual(t.byte_track_ids[0],99)
        self.assertNotIn(99,t._provisional_quarantined_track_ids)
        self.assertEqual(t.initialization['quarantined_slot_recoveries'][0]['support_track_ids'],[20,30,40])

    def test_old_id_visible_or_within_loss_window_cannot_be_replaced(self):
        for obs,now in [(boxes()+boxes((99,None,None,None)),2.),(boxes((99,20,30,40)),.5)]:
            t=self.make()
            for dt in [0.,.1]:self.review(t,obs,now+dt)
            self.assertEqual(t.byte_track_ids[0],10)

    def test_insufficient_conflicting_or_competing_support_does_not_recover(self):
        for mode in ['two_peers','competition','far','disabled','hand']:
            t=self.make();obs=boxes((99,20,30,40));hands=[]
            if mode=='two_peers':obs=obs[:-1]
            if mode=='competition':
                obs += [dict(class_name='wafer_slot_filled',confidence=.95,track_id=100,xyxy=[105,95,125,115])]
            if mode=='far':obs[0]['xyxy']=[30,30,50,50]
            if mode=='hand':hands=[dict(xyxy=[85,85,115,115])]
            for now in [2.,2.1]:t._review_quarantined_slot_recovery(obs,hands,now,mode!='disabled',ROI)
            self.assertEqual(t.byte_track_ids[0],10,mode)

    def test_other_group_ownership_is_preserved(self):
        t=self.make();t.track_store=SimpleNamespace(tracks={
            10:dict(last_seen=0.,owner=('unload',1),slot_id=1),
            99:dict(owner=('unload',2),slot_id=1)})
        for now in [2.,2.1]:self.review(t,boxes((99,20,30,40)),now)
        self.assertEqual(t.byte_track_ids[0],10)

    def test_existing_filled_baseline_and_later_unload_are_used_once(self):
        t=SlotGroupTracker(POINTS,confirm_seconds=.1,minimum_frames=2,visual_reversal_review_seconds=.1)
        s=RoiGroupSequence(t,ROI)
        for i in range(4):s.update(boxes(),i*.1)
        t._provisional_quarantined_track_ids={99}
        for i in range(4,16):s.update(boxes((None,20,30,40)),i*.1)
        for i in range(16,22):s.update(boxes((99,20,30,40)),i*.1)
        self.assertEqual(t.byte_track_ids[0],99)
        self.assertEqual(t.slots[0].confirmed,'filled')
        for i in range(22,35):s.update(boxes((99,20,30,40),empty=(0,)),i*.1)
        events=[e for e in t.events if e['slot_id']==1 and e['action']=='unload']
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['byte_track_id'],99)


if __name__=='__main__':unittest.main()
