"""验证结束汇总中的未确认、未出现、已关闭和未退出群组，不依赖模型推理。"""
import json
import unittest

from industrial_inspection.tools import predict_slot_groups as predict


def snapshot(group_id,sequence=(),states=('empty',)*4,phase='unload',order='pending'):
    target='empty' if phase=='unload' else 'filled'
    return {'group_id':group_id,'phase':phase,'confirmed_event_sequence':list(sequence),
            'slots':[{'slot_id':i+1,'last_confirmed_state':state} for i,state in enumerate(states)],
            'all_four_target_previously_verified':all(state==target for state in states),
            'order_result':order}


def summary(current,closed=(),processed=10,status='end_of_stream'):
    return {'phase':current['phase'],'group_count':5,'processed_frames':processed,'status':status,
            'closed_groups':[{'group_id':s['group_id'],'snapshot':s} for s in closed],
            'final_group_snapshot':current}


class GroupProcessReportTests(unittest.TestCase):
    def test_report_uses_reviewed_order_and_completion_without_changing_raw_evidence(self):
        current=snapshot(3,(4,2,1,3),states=('filled','empty','empty','empty'),order='fail')
        current['alarm_order_result']='pass'
        current['slots'][0]['reviewed_last_confirmed_state']='empty'
        report=predict.build_process_report(summary(current))
        self.assertEqual(report['matrix'][2],[1,1,1,1])
        self.assertEqual(report['groups'][2]['order_result'],'pass')
        self.assertEqual(current['order_result'],'fail')
        self.assertEqual(current['slots'][0]['last_confirmed_state'],'filled')

    def test_partial_current_group_and_unseen_groups_have_distinct_matrix_cells(self):
        first=snapshot(1,(2,1,3,4),order='pass')
        second=snapshot(2,(2,1),states=('empty','empty','filled','unknown'))
        report=predict.build_process_report(summary(second,[first]))
        self.assertEqual(report['matrix'],[[1,1,1,1],[1,1,0,0],[None]*4,[None]*4,[None]*4])
        self.assertTrue(report['groups'][0]['completed'])
        self.assertFalse(report['groups'][1]['completed'])
        self.assertFalse(report['groups'][2]['observed'])
        self.assertEqual(report['groups'][1]['sequence'],[2,1])
        json.dumps(report,allow_nan=False)

    def test_initially_empty_without_unload_evidence_is_not_completed(self):
        current=snapshot(1)
        report=predict.build_process_report(summary(current))
        self.assertEqual(report['matrix'][0],[0,0,0,0])
        self.assertFalse(predict.process_completed(current))

    def test_refilled_slot_is_not_marked_completed(self):
        current=snapshot(1,(2,1,3,4),states=('empty','empty','empty','filled'))
        report=predict.build_process_report(summary(current))
        self.assertEqual(report['matrix'][0],[1,1,1,0])
        self.assertFalse(report['groups'][0]['completed'])
        self.assertFalse(predict.process_completed(current))

    def test_closed_snapshot_is_not_replaced_by_final_waiting_state(self):
        closed=snapshot(5,(2,1,3,4),order='pass')
        current=snapshot(5,states=('unknown',)*4)
        report=predict.build_process_report(summary(current,[closed]))
        self.assertEqual(report['matrix'][4],[1,1,1,1])
        self.assertEqual(report['groups'][4]['sequence'],[2,1,3,4])

    def test_zero_processed_frames_does_not_claim_group_was_seen(self):
        report=predict.build_process_report(summary(snapshot(1),processed=0,status='user_stopped'))
        self.assertEqual(report['matrix'],[[None]*4]*5)

    def test_completion_and_order_validation_are_separate(self):
        current=snapshot(1,(1,2,3,4),order='fail')
        report=predict.build_process_report(summary(current))
        self.assertTrue(report['groups'][0]['completed'])
        self.assertEqual(report['groups'][0]['order_result'],'fail')
        self.assertTrue(predict.process_completed(current))

    def test_load_phase_and_early_stop_are_labeled_correctly(self):
        current=snapshot(3,(1,3,4),states=('filled','empty','filled','filled'),phase='load')
        data=summary(current,status='frame_limit')
        data['display_absolute_slot_numbers']=True
        data['display_slot_numbering']={'3': {'mapping': predict._number_map(3, 2, (1,3,4,2))}}
        report=predict.build_process_report(data)
        self.assertEqual(report['matrix'][2],[1,0,1,1])
        text=predict.format_process_report(report)
        self.assertIn('游星片槽位上料完成矩阵',text)
        self.assertIn('G3：S1 → S3 → S4',text)
        self.assertIn('G3：9 → 10 → 11',text)
        self.assertIn('G1：未记录',text)
        self.assertIn('已处理视频范围',text)

    def test_numbering_starts_at_first_slot_and_wraps_per_group(self):
        self.assertEqual(predict._number_map(1,2,(1,3,4,2)), {2:1,1:2,3:3,4:4})
        self.assertEqual(predict._number_map(2,2,(1,3,4,2)), {2:5,1:6,3:7,4:8})
        self.assertEqual(predict._number_map(5,4,(1,3,4,2)), {4:17,2:18,1:19,3:20})

    def test_display_mapping_follows_unload_even_if_load_starts_elsewhere(self):
        current=snapshot(2,(3,1),states=('filled','empty','filled','empty'),phase='load')
        data=summary(current,[snapshot(2,(2,1,3,4))])
        data['phase']='unload'
        data['display_absolute_slot_numbers']=True
        data['display_slot_numbering']={'2': {'mapping': predict._number_map(2,2,(1,3,4,2))}}
        report=predict.build_process_report(data,'load')
        self.assertEqual(report['groups'][1]['display_sequence'],[7,6])
        self.assertIn('G2：7 → 6',predict.format_process_report(report))

    def test_recovered_unload_anchors_numbers_in_both_phases(self):
        unload = snapshot(3, (4, 1, 2, 3))
        load = snapshot(3, (2, 4), phase='load')
        data = summary(load, [unload])
        data['phase'] = 'unload'
        data['events'] = [
            {'group_id': 3, 'phase': 'unload', 'slot_id': 1, 'expected_action': True,
             'time_upper': 12., 'reported_at': 12.2},
            {'group_id': 3, 'phase': 'unload', 'slot_id': 4, 'expected_action': True,
             'time_upper': 11., 'reported_at': 13.},
        ]
        unload_report = predict.build_process_report(data, 'unload')
        group = unload_report['groups'][2]
        self.assertEqual(group['clockwise_start_slot_id'], 4)
        self.assertEqual(group['sequence'], [4, 1, 2, 3])
        self.assertEqual(group['clockwise_sequence'], [1, 3, 2, 4])
        self.assertEqual(group['continuous_sequence'], [9, 11, 10, 12])
        original, continuous = predict.format_process_report(unload_report).split(
            '\n\n游星片下料顺序（跨组顺时针编号）\n')
        self.assertIn('游星片下料顺序（原槽号）\nG1：未记录\nG2：未记录\nG3：S4 → S1 → S2 → S3',
                      original)
        self.assertIn('G3：9 → 11 → 10 → 12', continuous)
        load_group = predict.build_process_report(data, 'load')['groups'][2]
        self.assertEqual(load_group['clockwise_sequence'], [2, 1])
        self.assertEqual(load_group['continuous_sequence'], [10, 9])

    def test_tied_first_events_leave_start_unresolved(self):
        current = snapshot(1, (4, 2, 1))
        data = summary(current)
        data['events'] = [
            {'group_id': 1, 'phase': 'unload', 'slot_id': slot_id,
             'expected_action': True, 'time_upper': 10.}
            for slot_id in (4, 2)
        ]
        report = predict.build_process_report(data)
        group = report['groups'][0]
        self.assertIsNone(group['clockwise_start_slot_id'])
        self.assertEqual(group['clockwise_sequence'], [])
        self.assertEqual(group['continuous_sequence'], [])
        text = predict.format_process_report(report)
        self.assertIn('游星片下料顺序（原槽号）\nG1：S4 → S2 → S1', text)
        self.assertIn('游星片下料顺序（跨组顺时针编号）\nG1：起点待确认', text)

    def test_load_only_anchors_numbers_to_first_load_even_in_absolute_display(self):
        current = snapshot(2, (3, 4, 1), phase='load')
        data = summary(current)
        data['clockwise_order'] = [1, 3, 4, 2]
        data['display_absolute_slot_numbers'] = True
        data['display_slot_numbering'] = {'2': {'mapping': predict._number_map(2, 1, (1, 3, 4, 2))}}
        report = predict.build_process_report(data)
        group = report['groups'][1]
        self.assertEqual(group['clockwise_start_slot_id'], 3)
        self.assertEqual(group['clockwise_sequence'], [1, 2, 4])
        self.assertEqual(group['continuous_sequence'], [5, 6, 8])
        text = predict.format_process_report(report)
        self.assertIn('游星片上料顺序（原槽号）\nG1：未记录\nG2：S3 → S4 → S1', text)
        self.assertIn('游星片上料顺序（跨组顺时针编号）\nG1：未记录\nG2：5 → 6 → 8', text)

    def test_incomplete_groups_reserve_their_full_number_ranges(self):
        groups = [snapshot(1, (2,)), snapshot(2, (4, 1)), snapshot(4, (1, 3, 4, 2))]
        report = predict.build_process_report(summary(snapshot(5, (3, 4)), groups))
        self.assertEqual([g['continuous_sequence'] for g in report['groups']],
                         [[1], [5, 7], [], [13, 14, 15, 16], [17, 18]])


if __name__ == '__main__':
    unittest.main(verbosity=2)
