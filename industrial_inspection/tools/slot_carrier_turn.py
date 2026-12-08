"""Observe physical carrier transfers without S numbers or empty/full events."""
from collections import deque
from itertools import combinations

import cv2
import numpy as np


class CarrierTurnMonitor:
    def __init__(self, contour, *, lost_seconds=1.2, distance_px=40., motion_ratio=.5,
                 settle_seconds=.1, stability_ratio=.1, boundary_margin_px=4.):
        self.contour = np.asarray(contour, dtype=np.float32)
        self.lost_seconds, self.distance_px = lost_seconds, distance_px
        self.motion_ratio, self.settle_seconds = motion_ratio, settle_seconds
        self.stability_ratio = stability_ratio
        self.boundary_margin_px = boundary_margin_px
        self.closed_tracks = {}
        self.reset()

    def retire(self, track_ids, now):
        self.closed_tracks.update({tid:float(now) for tid in track_ids if tid is not None})

    def observe_closed_tracks(self, candidates, now):
        self.closed_tracks = {tid:t for tid,t in self.closed_tracks.items() if now-t<=self.lost_seconds}
        for obj in candidates:
            if obj.get('track_id') in self.closed_tracks:
                self.closed_tracks[obj['track_id']] = now

    def reset(self):
        self.anchors = {}
        self.moving = False
        self.started_at = None
        self.support_ids = ()
        self.stop_samples = deque()
        self.recent = {}
        self.diagnostic = {'status': 'waiting_for_motion'}

    def update(self, candidates, now, enabled=True):
        if not enabled:
            self.reset()
            return None
        visible = {}
        duplicate = set()
        self.observe_closed_tracks(candidates,now)
        for obj in candidates:
            tid = obj.get('track_id')
            if tid in self.closed_tracks:
                self.closed_tracks[tid] = now
                continue
            if (tid is None or obj.get('conflict') or obj.get('detection_source') == 'local_crop'
                    or cv2.pointPolygonTest(self.contour, tuple(map(float,obj['center'])), True)
                    < -self.distance_px):
                continue
            if tid in visible:
                duplicate.add(tid)
            visible[tid] = obj
        for tid in duplicate:
            visible.pop(tid)
        self.anchors = {tid:a for tid,a in self.anchors.items()
                        if now-a['seen'] <= self.lost_seconds}
        for tid, obj in visible.items():
            state = obj['class_name']
            if tid not in self.anchors or self.anchors[tid]['state'] != state:
                self.anchors[tid] = dict(point=np.asarray(obj['center']).copy(), since=now,
                                         seen=now, state=state)
            self.anchors[tid]['seen'] = now
            history = self.recent.setdefault(tid,deque())
            history.append((now,np.asarray(obj['center']).copy()))
            while len(history)>1 and now-history[1][0] >= .25:
                history.popleft()
        self.recent = {tid:h for tid,h in self.recent.items() if now-h[-1][0]<=self.lost_seconds}
        recent_vectors = {tid:np.asarray(obj['center'])-self.recent[tid][0][1]
                          for tid,obj in visible.items() if now-self.recent[tid][0][0] >= .2}
        def moving_pair(vectors, threshold):
            return any(min(np.linalg.norm(a),np.linalg.norm(b))>threshold
                       and np.dot(a,b) >= .5*np.linalg.norm(a)*np.linalg.norm(b)
                       for a,b in combinations(vectors.values(),2))
        if not self.moving:
            vectors = {tid:np.asarray(obj['center'])-self.anchors[tid]['point']
                       for tid,obj in visible.items() if now-self.anchors[tid]['since'] >= .25}
            pairs = []
            for i,j in combinations(vectors,2):
                spacing = np.linalg.norm(self.anchors[i]['point']-self.anchors[j]['point'])
                a,b = vectors[i],vectors[j]
                na,nb = np.linalg.norm(a),np.linalg.norm(b)
                third = any(k not in (i,j) and np.linalg.norm(v)>=self.distance_px*self.motion_ratio
                            and np.dot(v,a)>=.5*np.linalg.norm(v)*na
                            and np.dot(v,b)>=.5*np.linalg.norm(v)*nb for k,v in vectors.items())
                outside = any(cv2.pointPolygonTest(self.contour,
                    tuple(map(float,visible[tid]['center'])),True)<=-self.boundary_margin_px for tid in (i,j))
                if (spacing >= self.distance_px and min(na,nb) >= spacing*self.motion_ratio
                        and 1/3 <= na/max(nb,1e-9) <= 3 and np.dot(a,b) >= .5*na*nb
                        and (third or outside)):
                    pairs.append((min(na,nb),i,j,spacing))
            if not pairs or not moving_pair(recent_vectors,self.distance_px*self.stability_ratio):
                return None
            _,i,j,self.spacing = max(pairs)
            self.moving, self.started_at, self.support_ids = True,float(now),(i,j)
            self.stop_samples.clear()
        # Require a quiet interval across the visible motion, rather than just
        # a single pair stopping while the rest of the carrier still moves.
        support = [tid for tid in visible if cv2.pointPolygonTest(self.contour,
                           tuple(map(float,visible[tid]['center'])), True) >= 0]
        key = tuple(sorted(support))
        if len(key) >= 2 and not moving_pair(recent_vectors,self.spacing*self.stability_ratio):
            points = np.asarray([visible[tid]['center'] for tid in key])
            if (not self.stop_samples or self.stop_samples[0][1] != key
                    or np.max(np.linalg.norm(points-self.stop_samples[0][2],axis=1))
                    > self.spacing*self.stability_ratio):
                self.stop_samples.clear()
            self.stop_samples.append((now,key,points.copy()))
        else:
            self.stop_samples.clear()
        self.diagnostic = dict(status='moving', started_at=self.started_at,
                               support_track_ids=list(self.support_ids))
        if (len(self.stop_samples) < 3
                or now-self.stop_samples[0][0]+1e-9 < self.settle_seconds):
            return None
        event = dict(started_at=self.started_at, confirmed_at=float(now),
                     support_track_ids=list(self.support_ids), settled_track_ids=list(key))
        self.reset()
        # Seed the settled pose so one movement cannot be counted twice.
        for tid,obj in visible.items():
            self.anchors[tid] = dict(point=np.asarray(obj['center']).copy(), since=now,
                                     seen=now,state=obj['class_name'])
        self.diagnostic = dict(status='transfer_confirmed', **event)
        return event
