import unittest
from copy import deepcopy

from industrial_inspection.tools.slot_operation_alarms import final_loading_alarm


def report():
    return dict(started=True, finalized=True, all_filled=False,
        confirmed_filled_count=16, required_slot_count=20,
        groups=[dict(group_id=i, observed=i<5, slot_numbering_status='final' if i<5 else None,
            filled_slot_ids=list(range(1,5)) if i<5 else [], empty_slot_ids=[],
            unknown_slot_ids=[] if i<5 else [1,2,3,4], filled_count=4 if i<5 else 0,
            all_filled=i<5) for i in range(1,6)])


class FinalLoadingAlarmTests(unittest.TestCase):
    def test_unseen_fifth_group_still_alarms_at_door_close(self):
        value = report()
        original = deepcopy(value)
        alarm = final_loading_alarm(value, 194.2)
        self.assertEqual(alarm['type'], 'loading_incomplete_alarm')
        self.assertEqual(alarm['confirmed_count'], 16)
        self.assertEqual([g['group_id'] for g in alarm['groups']], [5])
        self.assertIn('未识别到该组', alarm['message'])
        self.assertEqual(value, original)

    def test_provisional_empty_fifth_group_is_also_incomplete(self):
        value = report()
        value['groups'][-1].update(observed=True, slot_numbering_status='provisional')
        self.assertIn('槽号尚未正式映射', final_loading_alarm(value, 194.2)['message'])

    def test_not_started_and_unconfirmed_door_close_do_not_alarm(self):
        for field in ('started', 'finalized'):
            value = report()
            value[field] = False
            self.assertIsNone(final_loading_alarm(value, 194.2))

    def test_twenty_filled_slots_do_not_alarm(self):
        value = report()
        value.update(all_filled=True, confirmed_filled_count=20)
        self.assertIsNone(final_loading_alarm(value, 194.2))


if __name__ == '__main__':
    unittest.main()
