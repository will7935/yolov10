"""ByteTrack-ID-based display and per-detection state records for slot tracks."""
from __future__ import annotations

import cv2

from industrial_inspection.tools.slot_group_tracker import SLOT_STATES


def quarantined_display_ids(snapshot):
    """Read display isolation from existing business decisions, without changing evidence."""
    ids = set(snapshot.get('transition_quarantine_track_ids', ()))
    ids.update(snapshot.get('outside_mapping_quarantine_track_ids', ()))
    ids.update(track['byte_track_id'] for track in snapshot.get('track_states', [])
               if track.get('byte_track_id') is not None and track.get('mapping_reason') in (
                   'transition_roi_quarantine', 'outside_mapping_quarantine', 'superseded_slot_track'))
    return ids


def draw_independent_track_states(frame, snapshot, roi_contour, *, radius):
    """Show current confirmed visual states without assigning group/slot numbers."""
    # 临时槽的组观察可能暂停，已确认的当前BT状态仍由独立层绘制。
    # 正式槽及接触推断的点继续由原组状态绘制，避免替换其状态语义。
    mapped = {slot.get('byte_track_id') for slot in snapshot.get('slots', [])
              if snapshot.get('slot_numbering_status') != 'provisional'
              or slot.get('confirmation_source') == 'hand_contact'}
    quarantined = quarantined_display_ids(snapshot)
    owners = {(None, None), (snapshot.get('phase'), snapshot.get('group_id'))}
    if snapshot.get('pending_group_id') is not None:
        owners.add((snapshot.get('pending_phase') or snapshot.get('phase'), snapshot['pending_group_id']))
    colors = {'empty': (0, 165, 255), 'filled': (40, 220, 80)}
    height, width = frame.shape[:2]
    for track in snapshot.get('track_states', []):
        center = track.get('center_xy')
        if (track.get('byte_track_id') is None or track['byte_track_id'] in mapped
                or track['byte_track_id'] in quarantined
                or track.get('state') not in colors or center is None
                or (track.get('phase'), track.get('group_id')) not in owners):
            continue
        x, y = map(float, center)
        if not (0 <= x < width and 0 <= y < height) or cv2.pointPolygonTest(
                roi_contour, (x, y), False) < 0:
            continue
        point = (round(x), round(y))
        cv2.circle(frame, point, radius+1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, point, radius, colors[track['state']], -1, cv2.LINE_AA)
    return frame


def slot_track_record(item, snapshot):
    """Attach the tracked slot's maintained status to a ByteTrack detection."""
    track_id = item.get("track_id")
    slot = next((slot for slot in snapshot.get("slots", [])
                 if track_id is not None and slot.get("byte_track_id") == track_id), None)
    record = dict(item)
    independent = next((track for track in snapshot.get('track_states', [])
                        if track_id is not None and track.get('byte_track_id') == track_id), None)
    if slot is None:
        record.update(slot_id=None, slot_state="unknown", last_confirmed_state="unknown",
                      formal_slot_id=None,
                      observation=SLOT_STATES.get(item.get("class_name"), "unknown"),
                      state_reason="unmapped_track", confirmation_source=None, group_id=None,
                      logical_track_id=track_id, reidentified_from_track_id=None,
                      reid_gap_seconds=None, reid_method=None)
        if independent is not None:
            record.update(slot_id=independent.get('slot_id'), formal_slot_id=independent.get('formal_slot_id'),
                          slot_state=independent['state'], last_confirmed_state=independent['last_confirmed_state'],
                          observation=independent['observation'], state_reason=independent['reason'],
                          confirmation_source=independent.get('confirmation_source'),
                          group_id=independent.get('group_id'), phase=independent.get('phase'),
                          logical_track_id=independent.get('logical_track_id', track_id),
                          reidentified_from_track_id=independent.get('reidentified_from_track_id'),
                          reid_gap_seconds=independent.get('reid_gap_seconds'),
                          reid_method=independent.get('reid_method'))
    else:
        formal = (slot["slot_id"] if snapshot.get("slot_numbering_status") == "final" else None)
        record.update(slot_id=formal, formal_slot_id=formal, slot_state=slot["state"],
                      last_confirmed_state=slot["last_confirmed_state"],
                      observation=slot["observation"], state_reason=slot["reason"],
                      confirmation_source=slot.get("confirmation_source"), group_id=slot["group_id"],
                      logical_track_id=(independent.get('logical_track_id', track_id)
                                        if independent is not None else track_id),
                      reidentified_from_track_id=(independent.get('reidentified_from_track_id')
                                                  if independent is not None else None),
                      reid_gap_seconds=(independent.get('reid_gap_seconds')
                                        if independent is not None else None),
                      reid_method=(independent.get('reid_method') if independent is not None else None))
        if (formal is None and independent is not None
                and slot.get('confirmation_source') != 'hand_contact'):
            # Waiting for a coherent quartet must not hide a track's otherwise
            # confirmed visual state (e.g. overflow pauses the group observer).
            record.update(slot_state=independent['state'], observation=independent['observation'],
                          last_confirmed_state=independent['last_confirmed_state'],
                          state_reason=independent['reason'],
                          confirmation_source=independent.get('confirmation_source'))
    record['mapping_reason'] = (independent.get('mapping_reason') if independent is not None
                                else 'bytetrack_id_pending' if track_id is None else
                                'unmapped_track' if slot is None else
                                'mapped' if record['formal_slot_id'] is not None else 'waiting_slot_numbering')
    record['mapping_status'] = ('final' if record['formal_slot_id'] is not None else
                                'provisional' if record['group_id'] is not None else 'unassigned')
    return record


def slot_track_label(item, snapshot):
    """Format a detection label from its ByteTrack identity and maintained state."""
    record = slot_track_record(item, snapshot)
    state_label = record["slot_state"]
    if state_label == "unknown" and record["last_confirmed_state"] != "unknown":
        state_label = f"{record['last_confirmed_state']}*"
    slot_label = ""
    if record['mapping_status'] == 'final':
        slot = next((s for s in snapshot.get('slots', []) if s.get('slot_id') == record['slot_id']), None)
        number = slot.get('display_slot_id') if slot else None
        suffix = (str(number) if number is not None else 'pending') if snapshot.get('display_absolute_slot_numbers', False) else f"S{record['slot_id']}"
        slot_label = f"G{record['group_id']}-{suffix} "
    else:
        slot_label = (f"G{record['group_id']} " if record['group_id'] is not None else '') + 'S:pending '
    detected = SLOT_STATES.get(item.get("class_name"), "unknown")
    actual_id = item.get('track_id') if item.get('track_id') is not None else '-'
    logical_id = record.get('logical_track_id')
    id_label = f"BT:{actual_id}"
    if logical_id is not None and str(logical_id) != str(actual_id):
        id_label += f"/L{logical_id}"
    return (f"{id_label} "
            f"{slot_label}{state_label} det:{detected} {item['confidence']:.2f}")
