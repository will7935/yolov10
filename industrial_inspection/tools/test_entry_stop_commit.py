"""Regression cases for settled excluded-box reuse ."""
import unittest
from industrial_inspection.tools import test_slot_template_reuse as fixtures
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, box


class EntryReuseStopTests(unittest.TestCase):
    def make(self):
        sequence, objects, admitted = fixtures.TemplateReuseIntegrationTests().make(phase='unload')
        sequence.excluded_template_stop_seconds = .3
        return sequence, objects, admitted

    def test_closed_owner_not_transferred_before_stable_review_finishes(self):
        sequence, objects, admitted = self.make()
        for now in (.3, .4, .5):
            selected = sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, now)
            self.assertEqual({o['track_id'] for o in selected}, {102, 104})
            self.assertEqual(sequence.track_store.owner(201), ('unload', 1))
        selected = sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .6)
        self.assertEqual(len(selected), 4)
        self.assertEqual(sequence.track_store.owner(201), ('unload', 2))

    def test_loading_keeps_existing_stability_gate(self):
        sequence, objects, admitted = fixtures.TemplateReuseIntegrationTests().make()
        sequence.excluded_template_stop_seconds = .3
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
        selected = sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .4)
        self.assertEqual(len(selected), 4)
        self.assertEqual(sequence.track_store.owner(201), ('load', 2))

    def test_moving_quartet_does_not_pass_review(self):
        sequence, objects, admitted = self.make()
        for frame in range(8):
            moving = [box(i, o['track_id'], REFERENCE+[frame*10, 0]) for i, o in enumerate(objects)]
            selected = sequence._reuse_excluded_by_template(moving, moving[1::2], sequence.tracker, .3+frame*.1)
            self.assertEqual(len(selected), 2)
            self.assertEqual(sequence.track_store.owner(201), ('unload', 1))

    def test_late_fresh_candidate_replaces_old_choice_before_commit(self):
        sequence, objects, admitted = self.make()
        for now in (.3, .4):
            sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, now)
        fresh = box(0, 301)
        sequence.track_store.observe([fresh], .45)
        for now in (.5, .6):
            selected = sequence._reuse_excluded_by_template([*objects, fresh], [*admitted, fresh], sequence.tracker, now)
        self.assertEqual({o['track_id'] for o in selected}, {301, 102, 203, 104})
        self.assertEqual(sequence.track_store.owner(201), ('unload', 1))



if __name__ == '__main__':
    unittest.main()
