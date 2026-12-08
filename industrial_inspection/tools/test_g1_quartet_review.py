"""Expired real points cannot count as current G1 initialization support."""
import unittest
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker


class G1QuartetReviewTests(unittest.TestCase):
    def test_expired_real_point_cannot_satisfy_initial_geometry(self):
        points = np.array([[100,100],[100,200],[200,100],[200,200]],dtype=float)
        parent = SlotGroupTracker(geometry_initialization_seconds=.1)
        provisional = SlotGroupTracker(points)
        provisional.byte_track_ids = [1,2,3,4]
        parent._provisional = provisional
        parent._provisional_last_real_centers = dict(enumerate(points.copy()))
        parent._provisional_missing_since = {3:0.}
        parent._initial_seen = {0,1,2,3}
        parent._initial_points, parent._initial_since, parent._initial_count = points.copy(),1.,5
        objects = [dict(class_name='wafer_slot_filled',confidence=.95,track_id=i+1,
                        xyxy=[x-15,y-10,x+15,y+10]) for i,(x,y) in enumerate(points[:3])]
        parent._initialize(parent._candidates(objects),[],2.,True,None,objects,
                           recheck_initial_unload=True)
        self.assertIsNone(parent.points)
        self.assertEqual(parent.initialization['reason'],'waiting_for_current_real_slot_support')


    def test_explicit_three_point_prediction_remains_supported(self):
        points = np.array([[100,100],[100,200],[200,100],[200,200]],dtype=float)
        parent = SlotGroupTracker(geometry_initialization_seconds=.1)
        provisional = SlotGroupTracker(points)
        provisional.byte_track_ids = [1,2,3,None]
        provisional.slots[3].geometry_inferred = True
        parent._provisional = provisional
        parent._provisional_inferred_slot_ids = {3}
        parent._provisional_last_real_centers = dict(enumerate(points.copy()))
        parent._provisional_missing_since = {3:0.}
        parent._initial_seen = {0,1,2}
        parent._initial_points, parent._initial_since, parent._initial_count = points.copy(),1.,5
        objects = [dict(class_name='wafer_slot_filled',confidence=.95,track_id=i+1,
                        xyxy=[x-15,y-10,x+15,y+10]) for i,(x,y) in enumerate(points[:3])]
        parent._initialize(parent._candidates(objects),[],2.,True,None,objects,
                           recheck_initial_unload=True)
        self.assertIsNotNone(parent.points)
        self.assertEqual(parent.initialization['inferred_slot_ids'],[4])


if __name__ == '__main__':unittest.main()
