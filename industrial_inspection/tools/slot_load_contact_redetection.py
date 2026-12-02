"""Short auxiliary-hand windows opened only by primary inferred-slot contact."""
import numpy as np

from industrial_inspection.tools.slot_local_redetection import _crop_bounds


class LoadContactHandRedetection:
    def __init__(self, loader, threshold, *, window_seconds=.3, crop_size=(180, 140),
                 imgsz=320, device='0', iou=.7):
        self.loader, self.model = loader, None
        self.threshold, self.window_seconds = threshold, window_seconds
        self.crop_size, self.imgsz, self.device, self.iou = crop_size, imgsz, device, iou
        self.windows = {}
        self.attempts = []
        self.total_attempts = 0

    def resolve(self, frame, tracker, index, hands, now, primary_contact, enabled):
        self.windows = {key: end for key, end in self.windows.items() if now <= end}
        slot = tracker.slots[index]
        key = (id(tracker), tracker.group_id, slot.slot_id, tracker.initialization.get('initialized_at'))
        box = slot.temporary_contact_box_xyxy
        eligible = (enabled and tracker.phase == 'load' and tracker._region_formal_numbering
            and tracker.points is not None and not tracker.identity_lost
            and slot.slot_id in tracker.initialization['inferred_slot_ids']
            and box is not None and not slot.geometry_observed
            and not tracker._predicted_load_is_locked(slot)
            and tracker.load_hand_contact_min_frames == 2
            and not slot.load_contact_pending
            and not (slot.prediction_contact is not None and slot.prediction_contact.pending))
        if not eligible:
            self.windows.pop(key, None)
            return [], None
        if primary_contact:
            # This frame is recorded exactly once by the normal state machine.
            if slot.load_contact_count == 0 and key not in self.windows:
                self.windows[key] = now+self.window_seconds
            return [], None
        if key not in self.windows:
            return [], None
        bounds = _crop_bounds(np.asarray(box).reshape(2, 2).mean(0), self.crop_size,
                              frame.shape[:2], keep_size=True)
        x1, y1, x2, y2 = bounds
        if x2-x1 < 32 or y2-y1 < 32:
            return [], None
        if self.model is None:
            self.model = self.loader()
        result = self.model.predict(frame[y1:y2, x1:x2], imgsz=self.imgsz, conf=self.threshold,
            device=self.device, iou=self.iou, agnostic_nms=False, verbose=False, save=False)[0]
        recovered = []
        for cls, score, xy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
            if self.model.names[int(cls)] == 'hand' and score >= self.threshold:
                recovered.append(dict(class_name='hand', class_id=int(cls), confidence=float(score),
                    xyxy=[xy[0]+x1, xy[1]+y1, xy[2]+x1, xy[3]+y1],
                    detection_source='load_contact_hand_crop'))
        attempt = dict(group_id=tracker.group_id, slot_id=slot.slot_id, time_seconds=float(now),
            window_expires_at=self.windows[key], crop_xyxy=list(bounds),
            prediction_box_xyxy=list(map(float, box)), hands=recovered)
        self.attempts.append(attempt)
        self.total_attempts += 1
        return recovered, attempt
