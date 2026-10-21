"""
pigment.trees — a luminous line tree (udbhava style) that grows causally.

  LineTree(...)     grows the geometry once (deterministic per seed):
                      * dome crown: attractors packed toward the rim, so the canopy reads as a full arc
                      * tropism: limbs reach up and out instead of drooping
                      * optional perch: a long near-horizontal limb on each side, part of the same tree
                      * roots that spread along the ground
  .paint(put, T0)   performs it: every limb starts when the pen reaching its fork arrives there;
                      big limbs carry a fainter braided second strand; peepal (heart, drip-tip) leaves
                      open after their twig is drawn; blossoms glow and twinkle along the upper arc;
                      a dim back layer of leaves gives depth.
  put(path, brush, medium, t, dur=None, **stroke_kw)  is any function that schedules a stroke at time t
  (World.put in the film, or LineTree.painter_put(p) for a plain Painter).
"""
import math
import numpy as np
from . import rules as R
from .tools import Rigger, Round, Mop, Luminous, Light, Gouache

f32 = np.float32


def _colonize(nodes, parent, att, step, influence, kill, iters, up, tropism, rng, frozen=()):
    nodes = [np.array(n, float) for n in nodes]; parent = list(parent)
    att = np.array(att, float)
    for _ in range(iters):
        if len(att) == 0: break
        N = np.array(nodes)
        d = np.linalg.norm(att[:, None, :] - N[None, :, :], axis=2)
        if len(frozen): d[:, list(frozen)] = np.inf          # these nodes never sprout (the perch stays clean)
        nearest = d.argmin(1); nd = d[np.arange(len(att)), nearest]
        act = nd < influence
        if not act.any(): break
        grow = {}
        for ai in np.where(act)[0]:
            ni = nearest[ai]; v = att[ai] - N[ni]; v /= (np.linalg.norm(v) + 1e-9)
            grow.setdefault(ni, []).append(v)
        for ni, vs in grow.items():
            v = np.mean(vs, 0)
            out = N[ni] - N[0]; out = out / (np.linalg.norm(out) + 1e-9)
            v = v + np.array(up) * tropism + out * tropism * 0.6 + rng.normal(0, 0.04, 2)
            v /= (np.linalg.norm(v) + 1e-9)
            nodes.append(N[ni] + v * step); parent.append(ni)
        N = np.array(nodes)
        d = np.linalg.norm(att[:, None, :] - N[None, :, :], axis=2).min(1)
        att = att[d > kill]
    return np.array(nodes), np.array(parent)


def leaf_outline(x, y, ang, L, rng):
    """a peepal leaf: heart-shaped base, broad shoulders, long drip tip. Returns (outline, midrib)."""
    half = [(0.0, 0.0), (-0.05, 0.20), (0.06, 0.42), (0.30, 0.53), (0.58, 0.44), (0.82, 0.22), (1.02, 0.07), (1.28, 0.0)]
    w = rng.uniform(0.85, 1.1)
    pts = half + [(u, -v) for u, v in half[-2:0:-1]] + [(0.0, 0.0)]
    ca, sa = math.cos(ang), math.sin(ang)
    P = np.array([(x + (u * ca - v * w * sa) * L, y + (u * sa + v * w * ca) * L) for u, v in pts])
    rib = np.array([(x + u * ca * L, y + u * sa * L) for u in (0.04, 0.5, 1.0)])
    return R.catmull(P, 5, closed=False), rib


class LineTree:
    def __init__(self, base=(640, 640), crown=(640, 300, 440, 230), seed=11, n_att=900, step=6.0, influence=95,
                 kill=11, trunk_top=None, perch=None, tropism=0.18, rim=0.45, roots=6):
        g = np.random.default_rng(seed)
        self.base = np.array(base, float); cx, cy, rx, ry = crown
        self.crown = crown
        # dome: upper half-ellipse plus a shallow skirt, attractors crowd toward the rim
        a = g.uniform(math.pi * 1.0 - 0.18, math.pi * 2.0 + 0.18, n_att)
        r = g.uniform(0, 1, n_att) ** rim
        att = np.c_[cx + np.cos(a) * r * rx, cy + np.sin(a) * r * ry]
        skirt = np.abs(np.sin(a)) < 0.35
        att[skirt, 1] += g.uniform(0, ry * 0.35, skirt.sum())
        # trunk: a slow S rising to the first fork
        top = trunk_top if trunk_top is not None else cy + ry * 0.55
        nt = max(2, int((self.base[1] - top) / step))
        nodes, parent = [self.base.copy()], [-1]
        for i in range(1, nt + 1):
            u = i / nt
            nodes.append(np.array([self.base[0] + 6 * math.sin(u * math.pi * 1.3) * (1 - u * 0.3), self.base[1] - u * (self.base[1] - top)]))
            parent.append(i - 1)
        self.perch_ids = []
        if perch is not None:        # (y, left_x, right_x): two near-horizontal limbs born on the trunk
            py, lx, rx_ = perch
            fork = int(np.argmin([abs(n[1] - py) for n in nodes]))
            for far in (lx, rx_):
                n = max(3, int(abs(far - self.base[0]) / step))
                prev = fork; ids = []
                for i in range(1, n + 1):
                    u = i / n
                    x = nodes[fork][0] + (far - nodes[fork][0]) * u
                    y = py + 3 * math.sin(u * math.pi) - 10 * u ** 2.2      # sags a touch, lifts at the end
                    nodes.append(np.array([x, y])); parent.append(prev); prev = len(nodes) - 1; ids.append(prev)
                self.perch_ids.append(ids)
        frozen = [i for ids in self.perch_ids for i in ids]
        N, P = _colonize(nodes, parent, att, step, influence, kill, 320, (0, -1), tropism, g, frozen)
        # pipe model radii
        rad = np.full(len(N), 0.8)
        for i in range(len(N) - 1, 0, -1):
            if P[i] >= 0: rad[P[i]] = (rad[P[i]] ** 2.4 + rad[i] ** 2.4) ** (1 / 2.4)
        if self.perch_ids:                  # a perch must look able to hold a bird: thick at the trunk, tapering
            r0 = rad[P[self.perch_ids[0][0]]] * 0.38
            for ids in self.perch_ids:
                for j, i in enumerate(ids):
                    rad[i] = max(rad[i], r0 * (1 - 0.75 * j / len(ids)))
        self.rref = float(rad.max())        # width reference, before the flare
        h = self.base[1] - N[:, 1]          # root flare
        trunk = np.arange(len(N)) <= nt
        rad[trunk] *= 1 + 0.9 * np.exp(-h[trunk] / 22)
        dist = np.zeros(len(N))
        for i in range(1, len(N)): dist[i] = dist[P[i]] + np.linalg.norm(N[i] - N[P[i]])
        self.N, self.P, self.rad, self.dist = N, P, rad, dist
        self.tips = R.tips(N, P)
        self.limbs = R.limbs(N, P, rad)
        self._idx = {tuple(np.round(n, 3)): i for i, n in enumerate(N)}
        # roots: spread along the ground, thinning
        self.roots = []
        for k in range(roots):
            s = -1 if k % 2 else 1
            L = g.uniform(60, 170) * (1 - 0.12 * (k // 2))
            x0, y0 = self.base
            ctrl = [(x0 + s * 2, y0 - 6), (x0 + s * L * 0.35, y0 + g.uniform(-1, 3)), (x0 + s * L, y0 + g.uniform(0, 5))]
            self.roots.append(R.catmull(np.array(ctrl), 12))
        self.g = g

    # ------------------------------------------------------------------ timing
    def arrive(self, i, T0, speed):
        d = self.dist[i]
        return T0 + d / speed * (1 - 0.3 * min(1, d / 600))       # the pen speeds up as it climbs

    @staticmethod
    def painter_put(p):
        def put(path, brush, med, t, dur=None, speed=240.0, **kw):
            if dur is None:
                L = float(np.linalg.norm(np.diff(np.asarray(path, float), axis=0), axis=1).sum())
                dur = max(0.04, L / speed)
            p.stroke(path, brush, med, at=t, dur=dur, **kw)
            return t + dur
        return put

    # ------------------------------------------------------------------ performance
    def paint(self, put, T0, speed=80.0, gold=(240, 196, 110), leaf=(90, 214, 196), blossom=(225, 245, 255),
              leaf_delay=1.0, leaf_keep=1.0, n_leaves=700, back_leaves=260, blossoms=46, width=3.4, glow=0.05,
              twinkle=None, seed=5):
        g = np.random.default_rng(seed)
        k = width / self.rref
        end = T0
        # roots first, quickly, as the seed cracks
        for r in self.roots:
            put(r, Rigger(1), Luminous(gold, glow=glow * 0.8), T0 - 0.6, dur=1.1, radii=np.linspace(1.3, 0.5, len(r)),
                taper=(0.0, 0.5), end_p=0.1, wobble=0.1)
        for pts, rr, depth in self.limbs:
            i0, i1 = self._idx[tuple(np.round(pts[0], 3))], self._idx[tuple(np.round(pts[-1], 3))]
            a, b = self.arrive(i0, T0, speed), self.arrive(i1, T0, speed)
            sm = R.catmull(pts, 3) if len(pts) > 3 else pts
            radii = np.interp(np.linspace(0, 1, len(sm)), np.linspace(0, 1, len(rr)), np.maximum(rr * k, 0.55))
            put(sm, Rigger(1), Luminous(gold, glow=glow), a, dur=max(0.05, b - a), radii=radii, taper=(0.0, 0.2), end_p=0.4, wobble=0.15)
            if rr.max() * k > 1.6 and len(sm) > 6:              # braided second strand on the big limbs
                tan = np.gradient(sm, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
                nor = np.c_[-tan[:, 1], tan[:, 0]]
                u = np.linspace(0, 1, len(sm))
                for s, ph in ((1, 0.0), (-1, 1.7)):
                    off = s * radii * 1.25 * np.sin(u * math.pi * (2 + len(sm) / 40) + ph) * (1 - u) ** 0.5
                    put(sm + nor * off[:, None], Rigger(1), Luminous(gold, glow=glow * 0.4, opacity=0.45), a + 0.15,
                        dur=max(0.05, b - a), radii=np.maximum(radii * 0.32, 0.45), taper=(0.1, 0.4), end_p=0.2, wobble=0.1)
            end = max(end, b)
        # leaves: one cluster per spot, hung off the twig tips, opening after the twig is drawn
        cx, cy = self.crown[0], self.crown[1]
        order = g.permutation(self.tips)
        seen, placed = set(), []
        for i in order:
            x, y = self.N[i]
            cell = (int(x // 15), int(y // 15))
            if cell in seen: continue
            seen.add(cell); placed.append(i)
        placed = placed[:n_leaves // 3 + 1]
        self.leaf_spots = []
        span = max(1.0, end - T0)
        dimleaf = tuple(int(c * 0.42) for c in leaf)
        # back layer: dim leaves inside the crown, for depth (drawn first, so the front leaves sit over them)
        for j in range(back_leaves):
            a = g.uniform(math.pi, 2 * math.pi); r = g.uniform(0.15, 0.85) ** 0.7
            x, y = cx + math.cos(a) * r * self.crown[2] * 0.95, cy + math.sin(a) * r * self.crown[3] * 0.9 + 25
            ol, rib = leaf_outline(x, y, g.uniform(0, 2 * math.pi), g.uniform(7, 11), g)
            t = T0 + span * (0.55 + 0.45 * r) + leaf_delay + g.uniform(0, 2.0)
            put(ol, Rigger(0.7), Luminous(dimleaf, glow=0.025, opacity=0.6), t, dur=0.3, taper=(.1, .2), end_p=.5, wobble=0.05)
        for i in placed:
            x, y = self.N[i]
            out = math.atan2(y - cy - 60, x - cx)
            t_tip = self.arrive(i, T0, speed) + leaf_delay
            for m in range(g.integers(2, 5)):
                if g.random() > leaf_keep and abs(x - cx) < self.crown[2] * 0.55: continue
                ang = math.atan2(math.sin(out) + 0.55, math.cos(out)) + g.normal(0, 0.6)      # outward, a little drooped
                L = g.uniform(9, 15)
                px, py = x + g.normal(0, 4), y + g.normal(0, 4)
                stem = (px + math.cos(ang) * 3, py + math.sin(ang) * 3)
                ol, rib = leaf_outline(stem[0], stem[1], ang, L, g)
                br = g.uniform(0.75, 1.0)
                col = tuple(int(min(255, c * br + (30 if g.random() < 0.12 else 0))) for c in leaf)
                t = t_tip + m * 0.12 + g.uniform(0, 0.5)
                put([(px, py), stem], Rigger(0.6), Luminous(col, glow=0.03), t, dur=0.08)
                put(ol, Rigger(0.85), Luminous(col, glow=0.07), t + 0.06, dur=0.35, taper=(.05, .15), end_p=.6, wobble=0.05)
                put(rib, Rigger(0.5), Luminous(col, glow=0.02, opacity=0.6), t + 0.35, dur=0.15, taper=(.1, .5), end_p=.2)
                self.leaf_spots.append((stem[0] + math.cos(ang) * L * 0.6, stem[1] + math.sin(ang) * L * 0.6))
        # blossoms along the upper arc
        cand = [i for i in placed if self.N[i][1] < cy + 20]
        g.shuffle(cand)
        self.blossom_spots = []
        for i in cand[:blossoms]:
            x, y = self.N[i] + g.normal(0, 5, 2)
            t = self.arrive(i, T0, speed) + leaf_delay + 1.2 + g.uniform(0, 1.5)
            u = np.linspace(0, 2 * math.pi, 14)
            put(np.c_[x + 2.5 * np.cos(u), y + 2.5 * np.sin(u)], Mop(7), Light(blossom, intensity=0.035), t, dur=0.6, taper=(0, 0), end_p=1)
            put(np.c_[x + 0.9 * np.cos(u), y + 0.9 * np.sin(u)], Round(g.uniform(1.1, 1.6)), Luminous((250, 252, 255), glow=0.25),
                t + 0.2, dur=0.25, taper=(0, 0), end_p=1)
            if twinkle: twinkle(x, y, blossom, 2.5, t + 0.8, period=float(g.uniform(2.5, 5)), amp=0.6, strength=0.25)
            self.blossom_spots.append((x, y))
        return end, end + leaf_delay + 2.5
