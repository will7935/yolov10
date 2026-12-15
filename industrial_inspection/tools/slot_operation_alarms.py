"""Turn confirmed slot evidence into order and group completion alarms."""

from collections import deque

import numpy as np

from industrial_inspection.tools.slot_group_tracker import sort_events_by_time_upper, slot_event_order_result


def g1_unload_expected_sequence(events, clockwise=(1, 3, 4, 2)):
    """Use G1's earliest confirmed action time, including late backfilled events."""
    confirmed = sort_events_by_time_upper(e for e in events
        if e.get('action') == 'unload' and e.get('expected_action')
        and e.get('confirmed_at') is not None and e.get('time_upper') is not None)
    if not confirmed:
        return None
    first = {e['slot_id'] for e in confirmed if e['time_upper'] == confirmed[0]['time_upper']}
    if len(first) != 1:
        return None
    slot = next(iter(first))
    cycle = list(clockwise)
    if slot not in cycle:
        return None
    index = cycle.index(slot)
    return cycle[index:]+cycle[:index]


def g1_unload_origin_reference(events, clockwise=(1, 3, 4, 2), *, closed=False, pending=False):
    """Keep the origin provisional until G1 closes and its evidence review ends."""
    expected = g1_unload_expected_sequence(events, clockwise)
    return {'source': 'g1_first_confirmed_unload', 'time_basis': 'time_upper',
            'expected_slot_sequence': expected,
            'status': ('unavailable' if expected is None else
                       'finalized' if closed and not pending else 'provisional')}


def reconcile_g1_origin_alarm(alarms, phase, group_id, current_alarms, now):
    """Retract only an obsolete origin mismatch; preserve all other alarm types."""
    key = (phase, group_id, 'slot_sequence_mismatch_alarm')
    previous = alarms.get(key)
    if previous is None:
        return []
    current = next((alarm for alarm in current_alarms if alarm['type'] == key[2]), None)
    if current is not None and all(previous.get(field) == current.get(field)
                                   for field in ('expected_slot_sequence', 'slot_sequence')):
        return []
    alarms.pop(key)
    previous.update(retracted=True, retracted_at=float(now))
    return [{'type': 'slot_sequence_mismatch_retracted', 'at': float(now),
             'phase': phase, 'group_id': group_id, 'reason': 'g1_origin_or_group_events_revised',
             'original_alarm_at': previous['at'],
             'previous_expected_slot_sequence': previous.get('expected_slot_sequence'),
             'previous_slot_sequence': previous.get('slot_sequence')}]


class SlotMotionAlarmReview:
    def __init__(self):
        self.groups = {}
        self.current = None

    @property
    def paused(self):
        if self.current is None:
            return True
        record = self.groups[self.current]
        return not record['stationary'] or record['motion_candidate'] is not None

    @staticmethod
    def _moving_pair(previous, current, threshold):
        vectors = [center-previous[tid] for tid, center in current.items() if tid in previous]
        vectors = [v for v in vectors if np.linalg.norm(v) >= threshold]
        return any(.5 <= np.linalg.norm(a)/np.linalg.norm(b) <= 2.
                   and np.dot(a, b) >= .8*np.linalg.norm(a)*np.linalg.norm(b)
                   for i, a in enumerate(vectors) for b in vectors[i+1:])

    def observe_group(self, snapshot, now):
        key = (snapshot['phase'], snapshot['group_id'])
        if self.current is not None and key != self.current:
            previous = self.groups[self.current]
            if previous['stationary']:
                previous['ranges'][-1]['end'] = now
                previous['stationary'] = False
        self.current = key
        record = self.groups.setdefault(key, {'stationary': False, 'history': deque(),
                                              'ranges': [], 'motion_candidate': None})
        points = {s['byte_track_id']: np.asarray(s['center_xy'], dtype=float)
                  for s in snapshot['slots'] if s.get('byte_track_id') is not None
                  and s.get('center_xy') is not None and not s.get('geometry_inferred')
                  and s.get('last_seen_at') == now and s.get('observation') in ('empty', 'filled')}
        boxes = [s['tracking_box_xyxy'] for s in snapshot['slots']
                 if s.get('byte_track_id') in points and s.get('tracking_box_xyxy') is not None]
        observations = {s['byte_track_id']: s['observation'] for s in snapshot['slots']
                        if s.get('byte_track_id') in points}
        scale = float(np.median([b[3]-b[1] for b in boxes]))/50. if boxes else 1.
        history = record['history']
        history.append((now, points, observations))
        while history and now-history[0][0] > .35:
            history.popleft()
        if len(history) < 2 or now-history[0][0] < .25-1e-9:
            return
        start, previous, prior_observations = history[0]
        consistent = {tid: center for tid, center in points.items()
                      if observations[tid] == prior_observations.get(tid)}
        stable_pair = sum(np.linalg.norm(center-previous[tid]) <= max(2., 3.*scale)
                          for tid, center in consistent.items()) >= 2
        if record['stationary']:
            if record['motion_candidate'] is not None and now-record['motion_candidate'][0] > .35:
                record['motion_candidate'] = None
            moving = self._moving_pair(previous, consistent, max(4., 6.*scale))
            if moving:
                if record['motion_candidate'] is None:
                    record['motion_candidate'] = (now, start)
                if now-record['motion_candidate'][0] >= .1-1e-9:
                    record['ranges'][-1]['end'] = max(record['ranges'][-1]['start'],
                                                     record['motion_candidate'][1])
                    record['stationary'] = False
                    record['motion_candidate'] = None
                    history.clear()
                    history.append((now, points, observations))
                    return
            elif stable_pair:
                record['motion_candidate'] = None
        if not record['stationary']:
            common = set.intersection(*(set(p) for _, p, _ in history))
            stable = [tid for tid in common if max(np.linalg.norm(p[tid]-points[tid])
                      for _, p, _ in history) <= max(2., 3.*scale)]
            if len(stable) >= 2:
                record['stationary'] = True
                record['ranges'].append({'start': start, 'end': None})

    def review(self, snapshot, events):
        record = self.groups.get((snapshot['phase'], snapshot['group_id']))
        if record is None:
            return list(events), []
        retained, ignored = [], []
        for event in events:
            at = event.get('time_upper', event.get('confirmed_at'))
            valid = any(r['start']-1e-6 <= at and (r['end'] is None or at <= r['end']+1e-6)
                        for r in record['ranges'])
            if valid:
                retained.append(event)
            else:
                ignored.append(dict(event, alarm_review_reason='outside_stationary_operation_window'))
        return retained, ignored


def _slot_label(slot_id, numbering):
    number = numbering.get(slot_id)
    return f"{number}（S{slot_id}）" if number is not None else f"S{slot_id}"


def final_loading_alarm(report, now):
    """A closed door must account for all twenty slots, including unseen groups."""
    if not report or not report.get('started') or not report.get('finalized') or report.get('all_filled'):
        return None
    missing = [dict(group) for group in report['groups'] if not group['all_filled']]
    count, required = report['confirmed_filled_count'], report['required_slot_count']
    headline = f"报警 上料未完成（{count}/{required}）"
    details = []
    for group in missing:
        slots = sorted(set(group['empty_slot_ids']) | set(group['unknown_slot_ids']))
        status = '未识别到该组' if not group['observed'] else (
            '槽号尚未正式映射' if group['slot_numbering_status'] != 'final' else
            '、'.join(f'S{i}' for i in slots)+' 未确认满槽')
        details.append(f"G{group['group_id']}（{group['filled_count']}/4）：{status}")
    return {'type': 'loading_incomplete_alarm', 'at': float(now), 'phase': 'load', 'group_id': None,
            'reason': 'hatch_closed', 'confirmed_count': count, 'required_count': required,
            'groups': missing, 'headline': headline, 'message': headline+'\n'+'\n'.join(details)}


def group_operation_alarms(snapshot, events, numbering, now, *, close_reason=None,
                           clockwise=(1, 3, 4, 2), motion_review=None, expected_sequence=None):
    phase, group_id = snapshot["phase"], snapshot["group_id"]
    action = "下料" if phase == "unload" else "上料"
    formal = snapshot["slot_numbering_status"] == "final"
    identity = {"at": float(now), "phase": phase, "group_id": group_id}
    alarms = []
    effective_events = sort_events_by_time_upper(events)
    ignored_motion = []
    if motion_review is not None:
        effective_events, ignored_motion = motion_review.review(snapshot, effective_events)
    result = (slot_event_order_result(effective_events, tuple(clockwise))
              if ignored_motion else snapshot["order_result"])
    snapshot["alarm_order_result"] = result
    snapshot["alarm_ignored_motion_events"] = ignored_motion
    snapshot["order_alarm_paused_for_motion"] = bool(motion_review is not None and motion_review.paused)
    # A reversal outside the operation window cannot erase a confirmed operation.
    # Keep raw states/events for audit; only the reviewed completion view changes.
    target = "empty" if phase == "unload" else "filled"
    ignored_keys = {(e['slot_id'], e['action'], e.get('time_upper')) for e in ignored_motion}
    ranges = (motion_review.groups.get((phase, group_id), {}).get('ranges', [])
              if motion_review is not None else [])
    confirmed_operations = sort_events_by_time_upper(e for e in events
        if e.get('expected_action') and e.get('action') == phase
        and e.get('to') == target and e.get('confirmed_at') is not None)
    completed_sequence = [e['slot_id'] for e in confirmed_operations]
    complete_history = (formal and len(completed_sequence) == 4
        and set(completed_sequence) == {1, 2, 3, 4}
        and slot_event_order_result(confirmed_operations, tuple(clockwise)) == 'pass'
        and (expected_sequence is None or completed_sequence == list(expected_sequence)))
    # The stop window may miss real early operations. Complete, valid records
    # establish order as well as coverage, unless a stationary reversal remains.
    if complete_history and not any(not e.get('expected_action') for e in effective_events):
        result = 'pass'
        snapshot['alarm_order_result'] = result
    for slot in snapshot['slots']:
        slot.pop('reviewed_last_confirmed_state', None)
        slot.pop('completion_review_reason', None)
        history = [e for e in sort_events_by_time_upper(events) if e['slot_id'] == slot['slot_id']]
        accepted = [e for e in effective_events if e['slot_id'] == slot['slot_id']]
        if not history:
            continue
        latest = history[-1]
        baseline = accepted[-1] if accepted else next((e for e in confirmed_operations
            if complete_history and e['slot_id'] == slot['slot_id']), None)
        if baseline is None:
            continue
        seen_at = slot.get('last_seen_at')
        stationary_observation = (seen_at is not None and slot.get('last_confirmed_state') == latest.get('to')
            and any(r['start'] <= seen_at and (r['end'] is None or seen_at <= r['end']) for r in ranges))
        if ((latest['slot_id'], latest['action'], latest.get('time_upper')) in ignored_keys
                and not latest.get('expected_action') and baseline.get('expected_action')
                and baseline.get('to') == target and not stationary_observation):
            slot['reviewed_last_confirmed_state'] = target
            slot['completion_review_reason'] = 'motion_reversal_after_confirmed_operation'
    if (formal and result == "fail"
            and (close_reason is not None or not snapshot.get('hand_trajectory_review_pending'))
            and (motion_review is None or not motion_review.paused or close_reason == 'hatch_closed')
            and (close_reason is not None or not snapshot.get("s4_inferred_load_pending"))):
        ordered = sort_events_by_time_upper(effective_events)
        sequence = [event["slot_id"] for event in ordered]
        if any(not event["expected_action"] for event in ordered):
            reason, detail = "unexpected_action", "出现与当前工序相反的动作"
        elif len(set(sequence)) < len(sequence):
            reason, detail = "repeated_slot", "同一槽位重复操作"
        else:
            reason, detail = "not_clockwise", "无法按顺时针环序解释"
        headline = f"报警 G{group_id} {action}顺序异常"
        original = " → ".join(f"S{slot_id}" for slot_id in sequence)
        continuous_sequence = [numbering.get(i) for i in sequence]
        continuous = " → ".join(str(number) if number is not None else "待编号"
                                for number in continuous_sequence) if numbering else "起点待确认"
        alarms.append({**identity, "type": "slot_order_alarm", "reason": reason,
            "slot_sequence": sequence, "continuous_sequence": continuous_sequence,
            "headline": headline, "message": (f"{headline}：{detail}\n原槽号顺序 {original}"
                                              f"\n跨组顺时针编号顺序 {continuous}")})
    if close_reason is None:
        return alarms

    target = "empty" if phase == "unload" else "filled"
    states = {slot["slot_id"]: slot.get("reviewed_last_confirmed_state", slot["last_confirmed_state"])
              for slot in snapshot["slots"]} if formal else {}
    missing = []
    details = []
    for slot_id in range(1, 5):
        state = states.get(slot_id, "unknown")
        if state == target:
            continue
        missing.append({"slot_id": slot_id, "continuous_slot_id": numbering.get(slot_id),
                        "last_confirmed_state": state})
        state_text = {"filled": "仍满", "empty": "仍空"}.get(state, "未确认")
        details.append(f"{_slot_label(slot_id, numbering)} {state_text}")
    if missing:
        confirmed_count = 4-len(missing)
        headline = f"报警 G{group_id} {action}未完成（{confirmed_count}/4）"
        alarms.append({**identity, "type": "group_incomplete_alarm", "reason": close_reason,
            "target_state": target, "confirmed_count": confirmed_count, "slots": missing,
            "headline": headline, "message": f"{headline}：{'，'.join(details)}"})
    else:
        # Early operations may legitimately precede the stationary alarm window.
        # Use the complete confirmed history for coverage, while the motion review
        # above continues to decide whether order/direction warrants a live alarm.
        operations = sort_events_by_time_upper([event for event in events
            if event.get("expected_action") and event.get("action") == phase])
        operated = {event["slot_id"] for event in operations}
        absent = [slot_id for slot_id in range(1, 5) if slot_id not in operated]
        if absent:
            headline = f"报警 G{group_id} {action}操作记录不完整（{4-len(absent)}/4）"
            detail = "，".join(f"{_slot_label(slot_id, numbering)} 缺少已确认{action}记录"
                              for slot_id in absent)
            sequence = [event["slot_id"] for event in operations]
            continuous = [numbering.get(slot_id) for slot_id in sequence]
            original = " → ".join(f"S{slot_id}" for slot_id in sequence) or "无"
            numbered = " → ".join(str(n) if n is not None else "待编号" for n in continuous) or "无"
            alarms.append({**identity, "type": "slot_operation_record_alarm",
                "reason": "missing_slot_operation", "close_reason": close_reason,
                "confirmed_count": 4-len(absent), "missing_slot_ids": absent,
                "slot_sequence": sequence, "continuous_sequence": continuous,
                "headline": headline, "message": (f"{headline}：{detail}\n原槽号顺序 {original}"
                                                    f"\n跨组顺时针编号顺序 {numbered}")})
        elif (expected_sequence is not None
                and len(expected_sequence) == 4 and set(expected_sequence) == {1, 2, 3, 4}
                and len(operations) == 4 and len(operated) == 4
                and len({e.get('time_upper') for e in operations}) == 4):
            # 完整组关闭后核对G1确定的统一起点；环序合法仍可能循环错位。
            sequence = [event['slot_id'] for event in operations]
            if sequence != list(expected_sequence):
                expected = ' → '.join(f'S{i}' for i in expected_sequence)
                actual = ' → '.join(f'S{i}' for i in sequence)
                headline = f'报警 G{group_id} {action}顺序与G1起点不一致'
                alarms.append({**identity, 'type': 'slot_sequence_mismatch_alarm',
                    'reason': 'g1_start_sequence_mismatch', 'close_reason': close_reason,
                    'expected_slot_sequence': list(expected_sequence), 'slot_sequence': sequence,
                    'continuous_sequence': [numbering.get(i) for i in sequence],
                    'headline': headline,
                    'message': f'{headline}\n统一期望原槽号顺序 {expected}\n实际{action}原槽号顺序 {actual}'})
    return alarms
