"""
astar_grid.py: "A*-Grid" baseline from the paper (Sec. IV-C):
"Each drone finds its own path via A* on a shared grid."

Our reading of that sentence (the paper gives no more detail):
  * one shared 3D grid, 26-connected moves, Euclidean step costs
  * the other drones' goal cells are obstacles (so paths bend around the formation, not through it)
  * every drone plans independently (no time dimension, no reservations), then follows its waypoints
    at full speed and slows down only on the last one
  * NO collision avoidance while flying, so drones that cross paths at the same moment collide

Use as a policy with sim.swarm_env.run_episode:
    run_episode(env, AStarGridPolicy(), formation, seed)
"""
import heapq
import itertools
import time

import numpy as np

_STEPS = [s for s in itertools.product((-1, 0, 1), repeat=3) if s != (0, 0, 0)]
_COST = [float(np.linalg.norm(s)) for s in _STEPS]


def astar(start, goal, blocked, shape):
    """26-connected A* on an integer grid. Returns a list of cells start..goal, or None."""
    if start == goal:
        return [start]
    gx, gy, gz = goal
    h = lambda c: ((c[0] - gx) ** 2 + (c[1] - gy) ** 2 + (c[2] - gz) ** 2) ** 0.5
    open_heap = [(h(start), 0.0, start)]
    g_best = {start: 0.0}
    parent = {}
    while open_heap:
        _, g, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        if g > g_best.get(cur, 1e18):
            continue
        for (dx, dy, dz), c in zip(_STEPS, _COST):
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if not (0 <= nxt[0] < shape[0] and 0 <= nxt[1] < shape[1] and 0 <= nxt[2] < shape[2]):
                continue
            if nxt in blocked:
                continue
            ng = g + c
            if ng < g_best.get(nxt, 1e18):
                g_best[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(open_heap, (ng + 1.0001 * h(nxt), ng, nxt))
    return None


class AStarGridPolicy:
    def __init__(self, cell=2.0, reach=1.0, margin=6.0):
        self.cell, self.reach, self.margin = cell, reach, margin
        self.paths, self.ptr = None, None
        self.plan_time = 0.0
        self.failed = 0

    def plan(self, env):
        t0 = time.perf_counter()
        pts = np.vstack([env.pos, env.targets])
        lo = pts.min(0) - self.margin
        lo[2] = 0.0
        hi = pts.max(0) + self.margin
        shape = tuple(np.ceil((hi - lo) / self.cell).astype(int) + 1)
        to_cell = lambda p: tuple(np.floor((np.asarray(p) - lo) / self.cell).astype(int))
        centre = lambda c: lo + (np.asarray(c) + 0.5) * self.cell
        goal_cells = [to_cell(t) for t in env.targets]
        counts = {}
        for g in goal_cells:
            counts[g] = counts.get(g, 0) + 1
        all_goals = set(goal_cells)
        self.paths, self.failed = [], 0
        for i in range(env.n):
            blocked = all_goals - {goal_cells[i]}
            cells = astar(to_cell(env.pos[i]), goal_cells[i], blocked, shape)
            if cells is None:                                   # no route: fly straight (counted as a failure)
                self.failed += 1
                cells = []
            pts_i = [env.pos[i].copy()] + [centre(c) for c in cells[1:-1]] + [env.targets[i].copy()]
            self.paths.append(np.array(self._smooth(pts_i, blocked, to_cell)[1:]))
        self.ptr = np.zeros(env.n, int)
        self.plan_time = time.perf_counter() - t0

    def _smooth(self, pts, blocked, to_cell):
        """Any-angle shortcut: from each waypoint jump to the farthest one whose straight line crosses no blocked cell."""
        def clear(a, b):
            k = int(np.linalg.norm(b - a) / (self.cell / 2)) + 1
            return all(to_cell(a + (b - a) * t) not in blocked for t in np.linspace(0, 1, k + 1))
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not clear(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out

    def __call__(self, env, obs):
        if env.steps == 0 or self.paths is None:
            self.plan(env)
        cmd = np.zeros((env.n, 3))
        for i in range(env.n):
            wps = self.paths[i]
            while self.ptr[i] < len(wps) - 1 and np.linalg.norm(wps[self.ptr[i]] - env.pos[i]) < self.reach:
                self.ptr[i] += 1
            vec = wps[self.ptr[i]] - env.pos[i]
            dist = np.linalg.norm(vec)
            last = self.ptr[i] == len(wps) - 1
            speed = min(env.v_max, dist) if last else env.v_max
            cmd[i] = vec / max(dist, 1e-9) * speed / env.v_max
        return cmd