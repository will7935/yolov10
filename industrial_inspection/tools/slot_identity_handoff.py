"""Geometric observation continuity and one handoff per carrier visit."""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _similarity(source, target, *, scale_bounds=(.8,1.2)):
    a, b = source.mean(0), target.mean(0)
    x, y = source-a, target-b
    if np.sum(x*x) < 1e-6:
        return None
    u, singular, vt = np.linalg.svd(x.T @ y)
    rotation = u @ vt
    if np.linalg.det(rotation)<0 and singular[-1]<=max(1e-8,singular[0]*1e-6):
        u[:,-1]*=-1
        rotation=u @ vt
    scale = singular.sum()/np.sum(x*x)
    if np.linalg.det(rotation) <= 0 or not scale_bounds[0] <= scale <= scale_bounds[1]:
        return None
    return scale*rotation, b-a @ (scale*rotation)


def associate_slots(points, track_ids, candidates, gate, ambiguity_ratio=.08, *, blocked=None,
                    freeze_new_ids=False):
    """IDs suggest correspondences; common measured geometry validates them."""
    points = np.asarray(points, dtype=float)
    info = dict(status='no_observations', recovered=[], rejected_track_ids=[])
    if not len(points) or not candidates:
        return {}, info
    centers = np.asarray([o['center'] for o in candidates], dtype=float)
    distances = np.linalg.norm(points[:, None]-centers[None, :], axis=2)
    mask = np.zeros_like(distances, dtype=bool) if blocked is None else blocked.copy()
    columns = {}
    for j, obj in enumerate(candidates):
        if obj.get('track_id') is not None:
            columns.setdefault(obj['track_id'], []).append(j)
    duplicate_cols = {j for cols in columns.values() if len(cols)>1 for j in cols}
    if duplicate_cols:
        mask[:, list(duplicate_cols)] = True
    identities = {i:columns[tid][0] for i,tid in enumerate(track_ids)
                  if tid is not None and len(columns.get(tid, ()))==1
                  and not mask[i, columns[tid][0]]}
    # Reject a dubious ID at its assigned slot; never move that same ID into
    # another slot through the geometric fallback before formal numbering.
    for row,col in identities.items():
        mask[[i for i in range(len(points)) if i!=row],col]=True
    projected = points.copy()
    hypotheses = []
    for pair in combinations(identities, 2):
        transform = _similarity(points[list(pair)], centers[[identities[i] for i in pair]])
        if transform is None:
            continue
        matrix, shift = transform
        layout = points @ matrix+shift
        if np.max(np.linalg.norm(layout-points, axis=1)) > 2*gate:
            continue
        errors = {i:np.linalg.norm(layout[i]-centers[j]) for i,j in identities.items()}
        inliers = [i for i,e in errors.items() if e <= max(2., gate*.4)]
        if len(inliers)>=2:
            hypotheses.append((len(inliers), sum(errors[i] for i in inliers), layout))
    hypotheses.sort(key=lambda h:(-h[0], h[1]))
    if hypotheses:
        best = hypotheses[0]
        competing = [h for h in hypotheses[1:] if h[0]==best[0] and h[1]-best[1]<gate*.1
                     and np.max(np.linalg.norm(h[2]-best[2], axis=1))>gate*.4]
        if not competing:
            projected = best[2]
    distances = np.linalg.norm(projected[:, None]-centers[None, :], axis=2)
    if len(points)>1:
        spacing = np.min(np.linalg.norm(points[:, None]-points[None, :], axis=2)
                         [np.triu_indices(len(points), 1)])
    else:
        spacing = gate
    margin = max(1., spacing*ambiguity_ratio)
    matches, used = {}, set()
    for row,col in identities.items():
        others = np.delete(distances[:, col], row)
        if distances[row,col]<=gate and (not len(others) or np.min(others)-distances[row,col]>=margin):
            matches[row]=col;used.add(col)
        else:
            info['rejected_track_ids'].append(candidates[col]['track_id'])
    rows = [i for i in range(len(points)) if i not in matches]
    cols = [j for j in range(len(candidates)) if j not in used and j not in duplicate_cols
            and (not freeze_new_ids or candidates[j].get('track_id') is None)]
    if rows and cols:
        costs = np.where(mask[np.ix_(rows, cols)], 1e6, distances[np.ix_(rows, cols)])
        costs = np.concatenate((np.where(costs<=gate, costs, 1e6),
                                np.full((len(rows), len(rows)), gate+1)), axis=1)
        rr, cc = linear_sum_assignment(costs)
        for a,b in zip(rr,cc):
            if b>=len(cols) or costs[a,b]>gate:
                continue
            row,col = rows[a],cols[b]
            alternatives = [distances[r,col] for r in rows if r!=row and not mask[r,col]]
            rivals = [distances[row,c] for c in cols if c!=col and not mask[row,c]]
            if ((alternatives and min(alternatives)-distances[row,col]<margin)
                    or (rivals and min(rivals)-distances[row,col]<margin)):
                continue
            matches[row]=col
            if track_ids[row] is not None and candidates[col].get('track_id') not in (None,track_ids[row]):
                info['recovered'].append(dict(slot_index=row, previous_track_id=track_ids[row],
                                              track_id=candidates[col]['track_id']))
    info.update(status='associated', support_count=len(matches), expected_centers=projected.tolist())
    return matches, info


class CarrierHandoff:
    """Observe real geometry independently of classification and slot state loss."""
    def __init__(self, *, motion_ratio=.5, settle_seconds=.1, rearm_seconds=.3,
                 stability_ratio=.05):
        self.motion_ratio,self.settle_seconds = motion_ratio,settle_seconds
        self.rearm_seconds,self.stability_ratio = rearm_seconds,stability_ratio
        self.identity = None
        self.serial = 0
        self.armed = self.moving = self.ready = False
        self.closed = False
        self.diagnostic = dict(status='waiting_group')

    def bind(self, identity, points, track_ids, now):
        if self.identity==identity:
            return
        self.armed = self.identity is None
        self.identity = identity
        self.points = np.asarray(points,dtype=float).copy()
        self.anchor = self.points.copy()
        self.track_ids = list(track_ids)
        self.anchor_ids = list(track_ids)
        self.anchor_observed = {i for i,tid in enumerate(track_ids) if tid is not None}
        self.spacing = float(np.min(np.linalg.norm(self.points[:,None]-self.points[None,:],axis=2)
                                    [np.triu_indices(4,1)]))
        self.at = now
        self.moving = self.ready = self.closed = False
        self.motion_at = None
        self._motion_candidate = None
        self.support = []
        self._stable = None
        self.diagnostic = dict(status='armed' if self.armed else 'waiting_new_group_stop')

    def observe(self, candidates, now, gate, *, enabled=True, direction=None,
                in_operation=lambda p:True, entry_layout=None):
        if self.identity is None or self.closed:
            return
        if not enabled:
            self._stable = None
            return
        matches, _ = associate_slots(self.points,self.track_ids,candidates,gate)
        real = {i:candidates[j] for i,j in matches.items() if candidates[j].get('track_id') is not None}
        if real:
            indices = list(real)
            measured = np.asarray([real[i]['center'] for i in indices],dtype=float)
            # Only measured centers accumulate travel. Propagating a transform
            # from a changing pair integrates box jitter into fictitious motion.
            self.points[indices]=measured
            for i,obj in real.items():self.track_ids[i]=obj['track_id']
        if self.armed:
            deltas = {i:self.points[i]-self.anchor[i] for i in real if i in self.anchor_observed}
            for i in real.keys()-self.anchor_observed:
                self.anchor[i]=self.points[i]
                self.anchor_observed.add(i)
            moved = {i:d for i,d in deltas.items() if np.linalg.norm(d)>=self.spacing*self.motion_ratio
                     and (direction is None or np.dot(d,direction)>=.3*np.linalg.norm(d))}
            pair = next(((i,j) for i,j in combinations(moved,2)
                if 1/3<=np.linalg.norm(moved[i])/np.linalg.norm(moved[j])<=3
                and np.dot(moved[i],moved[j])>=.5*np.linalg.norm(moved[i])*np.linalg.norm(moved[j])),None)
            if pair is not None and not self.moving:
                prior=self._motion_candidate
                if prior is None or now-prior['at']>.25 or prior['pair']!=pair:
                    prior=dict(pair=pair,since=now,count=0)
                prior.update(at=now,count=prior['count']+1);self._motion_candidate=prior
                if prior['count']>=2:
                    self.moving=True;self.motion_at=prior['since'];self.support=[i+1 for i in pair]
                    self._stable=None
            elif pair is None:
                self._motion_candidate=None
            returned=[i for i in self.anchor_observed for obj in candidates
                      if obj.get('track_id')==self.anchor_ids[i]
                      and np.linalg.norm(np.asarray(obj['center'])-self.anchor[i])<=self.spacing*.2]
            if self.moving and len(set(returned))>=3:
                self.moving=self.ready=False;self.motion_at=None;self.support=[]
                self._stable=self._motion_candidate=None
        # A departing carrier may stop near the exit with only two real slots
        # visible. Closing that visit must not wait for the next carrier's
        # numbering. Rearming the next turn still needs three stopped supports.
        stable_support = len(real)>=2 if self.moving else len(real)>=3 and in_operation(self.points.mean(0))
        layout = self.points.copy() if stable_support else None
        if self.moving and layout is None and entry_layout is not None:
            layout = entry_layout()
        if layout is None or (self.armed and not self.moving):
            self._stable=None
        else:
            prior=self._stable
            if (prior is None or now-prior['at']>.25
                    or np.max(np.linalg.norm(layout-prior['points'],axis=1))>max(2.,self.spacing*self.stability_ratio)):
                prior=dict(points=layout.copy(),since=now,count=0)
            prior.update(at=now,count=prior['count']+1);self._stable=prior
            seconds=self.settle_seconds if self.moving else self.rearm_seconds
            if prior['count']>=3 and now-prior['since']+1e-9>=seconds:
                if self.moving:self.ready=True
                else:
                    self.armed=True;self.anchor=self.points.copy()
                    self.anchor_observed=set(real);self._stable=None
        self.at=now
        self.diagnostic=dict(status='ready' if self.ready else 'moving' if self.moving else 'armed' if self.armed else 'waiting_new_group_stop',
            source_phase=self.identity[0],source_group_id=self.identity[1],motion_since=self.motion_at,
            support_slot_ids=list(self.support),stable_frames=0 if self._stable is None else self._stable['count'])

    def close(self, reason, now):
        if self.closed:return None
        self.serial+=1;self.closed=True
        return dict(handoff_id=self.serial,source_phase=self.identity[0],source_group_id=self.identity[1],
                    phase=self.identity[0],group_id=self.identity[1],
                    reason=reason,at=now,motion_since=self.motion_at,support_slot_ids=list(self.support))
