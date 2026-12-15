import unittest
from industrial_inspection.tools.slot_operation_alarms import (
    group_operation_alarms, g1_unload_expected_sequence,
    g1_unload_origin_reference, reconcile_g1_origin_alarm)


class LoadUnloadOrderAlarmTests(unittest.TestCase):
    def check(self, slots=(2,1,3,4), expected=(4,2,1,3), close='observed_roi_exit', tied=False):
        snapshot=dict(phase='load',group_id=4,slot_numbering_status='final',order_result='pass',
            slots=[dict(slot_id=i,last_confirmed_state='filled') for i in range(1,5)])
        events=[dict(slot_id=i,action='load',expected_action=True,time_lower=139.+n,
            time_upper=140. if tied else 140.+n,confirmed_at=141.+n,to='filled') for n,i in enumerate(slots)]
        return group_operation_alarms(snapshot,list(reversed(events)),{4:13,2:14,1:15,3:16},150.,
                                      close_reason=close,expected_sequence=expected)

    def test_rotated_clockwise_sequence_alarms_when_group_closes(self):
        alarm,=self.check()
        self.assertEqual(alarm['type'],'slot_sequence_mismatch_alarm')
        self.assertEqual(alarm['expected_slot_sequence'],[4,2,1,3])
        self.assertEqual(alarm['slot_sequence'],[2,1,3,4])

    def test_exact_sequence_does_not_alarm(self):
        self.assertEqual(self.check(slots=(4,2,1,3)),[])

    def test_no_early_alarm_while_group_is_still_open(self):
        self.assertEqual(self.check(close=None),[])

    def test_incomplete_or_absent_reference_does_not_set_an_arbitrary_start(self):
        for reference in (None,(),(4,2,1),(4,2,1,1)):
            with self.subTest(reference=reference):self.assertEqual(self.check(expected=reference),[])

    def test_equal_timestamps_do_not_establish_an_order(self):
        self.assertEqual(self.check(tied=True),[])

    def test_missing_action_keeps_existing_record_alarm(self):
        alarms=self.check(slots=(2,1,3))
        self.assertEqual([a['type'] for a in alarms],['slot_operation_record_alarm'])

    def test_first_confirmed_g1_unload_is_enough_to_set_shared_start(self):
        first=dict(slot_id=4,action='unload',expected_action=True,time_upper=1.,confirmed_at=1.2)
        self.assertEqual(g1_unload_expected_sequence([first]),[4,2,1,3])
        self.assertIsNone(g1_unload_expected_sequence([dict(first,confirmed_at=None)]))
        self.assertIsNone(g1_unload_expected_sequence([first,dict(first,slot_id=2)]))

    def test_clockwise_cycle_uses_first_slot_without_copying_later_g1_errors(self):
        events=[dict(slot_id=i,action='unload',expected_action=True,time_upper=n,confirmed_at=n+.2)
                for n,i in enumerate((2,4,3,1))]
        self.assertEqual(g1_unload_expected_sequence(events),[2,1,3,4])

    def test_subsequent_unload_must_use_same_start_as_loading(self):
        snapshot=dict(phase='unload',group_id=2,slot_numbering_status='final',order_result='pass',
            slots=[dict(slot_id=i,last_confirmed_state='empty') for i in range(1,5)])
        events=[dict(slot_id=i,action='unload',expected_action=True,time_upper=n,confirmed_at=n+.2)
                for n,i in enumerate((2,1,3,4))]
        alarms=group_operation_alarms(snapshot,events,{},10.,close_reason='observed_roi_exit',
                                      expected_sequence=[4,2,1,3])
        self.assertEqual(alarms[0]['reason'],'g1_start_sequence_mismatch')

    def test_late_earlier_action_revises_provisional_origin_before_close(self):
        second = dict(slot_id=2, action='unload', expected_action=True,
                      time_upper=26.34, confirmed_at=26.72, reported_at=27.26)
        first = dict(second, slot_id=4, time_upper=25.32, confirmed_at=30.92, reported_at=31.73)
        origin = g1_unload_origin_reference([second])
        self.assertEqual(origin['status'], 'provisional')
        self.assertEqual(origin['expected_slot_sequence'], [2, 1, 3, 4])
        origin = g1_unload_origin_reference([second, first], closed=True)
        self.assertEqual(origin['status'], 'finalized')
        self.assertEqual(origin['expected_slot_sequence'], [4, 2, 1, 3])
        self.assertEqual(origin['time_basis'], 'time_upper')

    def test_closed_g1_with_pending_evidence_does_not_finalize_origin(self):
        events = [dict(slot_id=4, action='unload', expected_action=True, time_upper=1., confirmed_at=2.)]
        self.assertEqual(g1_unload_origin_reference(events, closed=True, pending=True)['status'], 'provisional')
        self.assertEqual(g1_unload_origin_reference([], closed=True)['status'], 'unavailable')

    def test_origin_can_be_revised_after_group_was_previously_finalized(self):
        events = [dict(slot_id=2, action='unload', expected_action=True, time_upper=2., confirmed_at=3.)]
        self.assertEqual(g1_unload_origin_reference(events, closed=True)['expected_slot_sequence'], [2, 1, 3, 4])
        events.append(dict(events[0], slot_id=4, time_upper=1., confirmed_at=4.))
        self.assertEqual(g1_unload_origin_reference(events, closed=True)['expected_slot_sequence'], [4, 2, 1, 3])

    def test_recheck_retracts_only_obsolete_origin_alarm(self):
        previous, = self.check(expected=(2,1,3,4), slots=(4,2,1,3))
        key = ('load', 4, previous['type'])
        other = {'type': 'group_incomplete_alarm', 'at': 149.}
        alarms = {key: previous, ('load', 4, other['type']): other}
        current = self.check(slots=(4,2,1,3))
        corrections = reconcile_g1_origin_alarm(alarms, 'load', 4, current, 151.)
        self.assertNotIn(key, alarms)
        self.assertIs(alarms[('load', 4, other['type'])], other)
        self.assertEqual(corrections[0]['type'], 'slot_sequence_mismatch_retracted')
        self.assertTrue(previous['retracted'])

    def test_real_mismatch_is_retained_after_recheck(self):
        previous, = self.check()
        key = ('load', 4, previous['type'])
        alarms = {key: previous}
        self.assertEqual(reconcile_g1_origin_alarm(alarms, 'load', 4, self.check(), 151.), [])
        self.assertIs(alarms[key], previous)

    def test_changed_mismatch_replaces_stale_reference_instead_of_suppressing_alarm(self):
        previous, = self.check(expected=(1,3,4,2))
        key = ('load', 4, previous['type'])
        alarms = {key: previous}
        current = self.check()
        self.assertEqual(len(reconcile_g1_origin_alarm(alarms, 'load', 4, current, 151.)), 1)
        for alarm in current:
            alarms[('load', 4, alarm['type'])] = alarm
        self.assertEqual(alarms[key]['expected_slot_sequence'], [4,2,1,3])


if __name__=='__main__':unittest.main()
