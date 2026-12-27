"""The design of the watch: every part, drawn in millimetres, covered in letters and written to movement.npz.

You only need this to change the design:   pip install numpy shapely   then   python movement.py
watch.py reads the result and runs it.

A hand-wound movement laid out like a 16 1/2 ligne Swiss lever calibre with small seconds at six:
    barrel 84 -> centre 12,  centre 80 -> third 10,  third 60 -> fourth 8,  fourth 70 -> escape 7,  escape wheel 15 teeth
    = 18 000 beats an hour, five ticks a second.  Every tooth you see is one letter.
x is towards three o'clock, y towards twelve, z towards the dial. xy in mm, z in units (1 unit = 1 / U mm).
"""
import json
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Point, Polygon, LineString, MultiPoint, box
from shapely.ops import unary_union
from shapely import affinity

HERE = Path(__file__).parent
_n = np.load(HERE / "letters.npz"); PHRASES, DIGITS = json.loads(str(_n["phrases"])), _n["digits"]
PHRASES = [[(t, a) for t, a in p] for p in PHRASES]
GLYPHS = [(t, a) for p in PHRASES for t, a in p if t >= 0]
SLIM = [(t, a) for t, a in GLYPHS if .3 < a < .66]
rng = np.random.default_rng(1845)
TAU, U = 2 * np.pi, .0492
THIN = .48                                           # how slim the whole watch is: every height below is multiplied by this

# what things are made of (watch.py knows how each one shines)
GOLD, ROSE, PALE, DEEP, BRIGHT, STEEL, BLUE, RUBY, DARK, HANDS, LEATHER, THREAD, GLASS = range(13)

PARTS = []


def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
def pol(d, deg): return np.array([d * np.cos(np.radians(deg)), d * np.sin(np.radians(deg))])
def sweep(x, y): return ((np.pi / 2 - np.arctan2(y, x)) % TAU) / TAU


def run(length, em):
    """Words end to end, spaced to fill a line exactly -> tile, width, where."""
    size = lambda p: sum(a for _, a in p) * em
    gap, line, left = .30 * em, [], length
    while True:
        p = PHRASES[rng.integers(len(PHRASES))]
        if size(p) + gap > left:
            fits = [q for q in PHRASES if size(q) + gap <= left]
            if not fits: break
            p = fits[rng.integers(len(fits))]
        line.append(p); left -= size(p) + gap
    if not line:                                      # too short for a word: single letters
        n = max(1, int(length / (.62 * em))); return np.array([[*SLIM[rng.integers(len(SLIM))], (i + .5) * length / n] for i in range(n)])
    gap += left / len(line); x = gap / 2; out = []
    for p in line:
        for t, a in p:
            if t >= 0: out.append((t, a, x + a * em / 2))
            x += a * em
        x += gap
    return np.array(out)


class Part:
    """One piece of the watch. start, length: when its letters come; lift: how far it floats when the watch is apart."""
    def __init__(self, name, start, length, lift, at=(0, 0), group="a"):
        self.name, self.start, self.length, self.lift, self.at, self.group = name, start, length, lift, np.array(at, float), group
        self.id, self.rows, self.V, self.T, self.nv, self.back, self.zs, self.rs = len(PARTS), [], [], [], 0, False, THIN, 1.0
        PARTS.append(self)

    # --- raw letters and raw skin. p: x, y in mm, z in units
    def put(self, p, along, up, tw, em, stuff, order=None, lean=None):
        p = np.asarray(p, float); n = len(p)
        if not n: return
        q = p.copy(); q[:, :2] *= U; q[:, 2] *= self.zs; f = lambda v: np.broadcast_to(np.asarray(v, float), (n,))
        o = sweep(p[:, 0], p[:, 1]) if order is None else f(order)
        self.rows.append(np.column_stack([f(self.id), q, unit(np.broadcast_to(along, (n, 3)).astype(float)), f(em * U), unit(np.broadcast_to(up, (n, 3)).astype(float)), tw[:, 0], tw[:, 1], o, f(stuff),
                                          rng.normal(0, .05, n) if lean is None else f(lean), rng.random((n, 4))]))

    def hollow(self): self.rows[-1][:, 14] += .25        # a round, open piece: you see its far side through it, a little darker

    def skin(self, V, T):
        V = np.asarray(V, float).copy(); V[:, :2] *= U; V[:, 2] *= self.zs
        self.T.append(np.asarray(T, int) + self.nv); self.V.append(V); self.nv += len(V)

    # --- text along any path
    def trace(self, P, z, em, stuff, inside=None, closed=False, up=None, tilt=0.0, order=None, dz=None):
        """P: points of a line. Letters stand on it: flat, or tilted up out of the plane (tilt, radians; pi/2 = on edge)."""
        P = np.asarray(P, float)
        if closed: P = np.vstack([P, P[:1]])
        L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        if L[-1] < .3 * em: return
        n = max(8, int(L[-1] / (em * .25))); s = np.linspace(0, L[-1], n + 1)
        X = np.stack([np.interp(s, L, P[:, k]) for k in (0, 1)], 1)
        spans = [(0, L[-1])]
        if inside is not None:
            ok = np.concatenate([[False], shapely.contains_xy(inside, X[:, 0], X[:, 1]), [False]]); e = np.flatnonzero(ok[1:] != ok[:-1])
            spans = [(s[a], s[min(b, n) if b <= n else n]) for a, b in zip(e[::2], e[1::2] - 1)]
        for a, b in spans:
            if b - a < .45 * em: continue
            t = run(b - a, em); w = b - t[:, 2] if self.back else a + t[:, 2]
            p = np.stack([np.interp(w, L, P[:, k]) for k in (0, 1)], 1); q = np.stack([np.interp(np.minimum(w + .02, L[-1]), L, P[:, k]) for k in (0, 1)], 1); r = np.stack([np.interp(np.maximum(w - .02, 0), L, P[:, k]) for k in (0, 1)], 1)
            d = unit(q - r); nrm = np.stack([-d[:, 1], d[:, 0]], 1)
            zz = z + 0 * w if dz is None else z + dz * w / L[-1]
            self.put(np.column_stack([p, zz]), np.column_stack([-d if self.back else d, 0 * w]), np.column_stack([nrm * np.cos(tilt), np.full(len(w), np.sin(tilt))]), t, em, stuff,
                     None if order is None else order(w / L[-1]) if callable(order) else order)

    # --- solid pieces
    def face(self, shape, z, em, stuff, style="round", mid=(0, 0), angle=0.0, order=None, skin=True, margin=None):
        """Cover a flat shape. round: circles about mid.  waves: Geneva stripes.  pearls: small overlapping circles.  lines: straight."""
        if shape.is_empty: return
        x0, y0, x1, y1 = shape.bounds; m = em * .42 if margin is None else margin; inner = shape.buffer(-m); mid = np.array(mid, float)
        if style == "round":
            far = np.hypot(np.maximum(abs(x0 - mid[0]), abs(x1 - mid[0])), np.maximum(abs(y0 - mid[1]), abs(y1 - mid[1])))
            for r in np.arange(em * .55, far, em * .93):
                a = -np.linspace(0, TAU, max(16, int(TAU * r / (em * .4)))) + rng.random() * TAU
                self.trace(mid + r * np.stack([np.cos(a), np.sin(a)], 1), z, em, stuff, inner, order=order)
        elif style in ("lines", "waves"):
            c, s = np.cos(angle), np.sin(angle); R = np.hypot(x1 - x0, y1 - y0); o = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            for k, d in enumerate(np.arange(-R / 2, R / 2, em * .93)):
                a, b = o + [-s * d - c * R / 2, c * d - s * R / 2], o + [-s * d + c * R / 2, c * d + s * R / 2]
                n0 = len(self.rows); self.trace(np.array([a, b]), z, em, stuff, inner, order=order)
                if style == "waves":                        # Geneva stripes: each is a shallow hollow, so its letters turn over as you cross it and light slides along
                    q = (d / 2.5) % 1 * 2 - 1; t = .62 * q
                    for w in self.rows[n0:]:
                        up = w[:, 8:11]; w[:, 8:11] = up * np.cos(t) + np.array([0, 0, 1.]) * np.sin(t)
        elif style == "pearls":
            g = 1.9
            for j, y in enumerate(np.arange(y0 - g, y1 + g, g * .87)):
                for x in np.arange(x0 - g + (j % 2) * g / 2, x1 + g, g):
                    if not shapely.intersects_xy(shape.buffer(.4), x, y): continue
                    for r in (.80, .47, .16):                 # every pearl is a tiny dome
                        a = -np.linspace(0, TAU, 24) + rng.random() * TAU; self.trace(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), z, .34, stuff, inner, order=order, tilt=-.55 * r / .8)
        if skin: self.flat(shape, z)

    def flat(self, shape, z):
        for g in getattr(shape, "geoms", [shape]):
            if g.geom_type != "Polygon" or g.area < 1e-3: continue
            for t in shapely.constrained_delaunay_triangles(g.simplify(.02)).geoms:
                self.skin(np.column_stack([np.array(t.exterior.coords)[:3], np.full(3, z)]), [[0, 1, 2]])

    def edge(self, shape, z0, z1, em, stuff, skin=True, order=None):
        """The side of a flat piece: letters stand on edge, facing out."""
        n = max(1, int(round(abs(z1 - z0) * self.zs / U / (em * .95))))
        for g in getattr(shape, "geoms", [shape]):
            if g.geom_type != "Polygon": continue
            for ring, hole in [(g.exterior, 0)] + [(i, 1) for i in g.interiors]:
                P = np.array(ring.coords)[:-1]
                if ring.is_ccw == bool(hole): P = P[::-1]          # so the words read from outside
                for k in range(n): self.trace(P, z0 + (k + .5) * (z1 - z0) / n, em, stuff, closed=True, tilt=np.pi / 2, order=order)
                if skin:
                    Q = np.array(ring.simplify(.02).coords); m = len(Q); i = np.arange(m - 1)
                    self.skin(np.vstack([np.column_stack([Q, np.full(m, z)]) for z in (z0, z1)]), np.vstack([np.stack([i, i + 1, i + m], 1), np.stack([i + 1, i + m + 1, i + m], 1)]))

    def bevel(self, shape, z, em, stuff, face, order=None):
        """Anglage: the polished 45 degree edge round a bridge. One line of letters, turned half way over."""
        for g in getattr(shape.buffer(-em * .30), "geoms", [shape.buffer(-em * .30)]):
            if g.is_empty: continue
            for ring in [g.exterior, *g.interiors]:
                ccw = ring.is_ccw; P = np.array(ring.coords)[:-1]
                if not ccw: P = P[::-1]
                inward = 1 if ring is g.exterior else -1
                self.trace(P, z, em, stuff, closed=True, tilt=np.pi / 4 * face * inward, order=order)

    def slab(self, shape, back, front, em, stuff, style="round", show="both", trim=BRIGHT, under=DEEP, side=None, **kw):
        """A plate or bridge with a finished face, polished bevels and sides. back < front."""
        b = em * .55; core = shape.buffer(-em * .62); sk = shape.buffer(-em * .30)
        if show in ("both", "front"): self.face(core, front, em, stuff, style, skin=False, **kw); self.bevel(shape, front - .004, em * .92, trim, 1); self.flat(sk, front - .003)
        else: self.face(core, front, em * 1.25, under, "round", skin=False); self.flat(sk, front - .003)
        was, self.back = self.back, True
        if show in ("both", "back"): self.face(core, back, em, stuff, style, skin=False, **kw); self.bevel(shape, back + .004, em * .92, trim, -1); self.flat(sk, back + .003)
        else: self.face(core, back, em * 1.25, under, "round", skin=False); self.flat(sk, back + .003)
        self.back = was
        if front - back > .02: self.edge(shape, back + b * U * .6, front - b * U * .6, em * .9, side if side is not None else stuff)

    def rod(self, r, z0, z1, em, stuff, order=.5, columns=None):
        """A round shaft along z: letters climb it, turned on their side."""
        n = columns or max(3, int(round(TAU * r / (em * .9)))); L = abs(z1 - z0) * self.zs / U
        for k in range(n):
            a = (k + .5 * (k % 2)) * TAU / n; t = run(L, em); o = 0 * t[:, 0]
            self.put(np.column_stack([o + r * np.cos(a), o + r * np.sin(a), z0 + (z1 - z0) * t[:, 2] / L]), [0, 0, 1], [np.sin(a), -np.cos(a), 0], t, em, stuff, order); self.hollow()

    def teeth(self, N, m, z, stuff, em=None, r=None, turn=0.0, tilt=0.0):
        """One letter for every tooth, standing out from the rim. The first points along x, so wheels can be meshed exactly."""
        a = turn + np.arange(N) * TAU / N; em = em or min(3.05 * m, 1.45 * np.pi * m / .55); r = (m * N / 2 if r is None else r) - .04 * m
        g = np.array([SLIM[i] for i in rng.integers(len(SLIM), size=N)], float); c, s, o = np.cos(a), np.sin(a), 0 * a
        self.put(np.column_stack([r * c, r * s, o + z]), np.column_stack([s, -c, o]), np.column_stack([c * np.cos(tilt), s * np.cos(tilt), o + np.sin(tilt)]), g, em, stuff, sweep(c, s), 0.0)
        q = np.array([[r - .9 * m, -.27], [r + .8 * m, -.13], [r + .8 * m, .13], [r - .9 * m, .27]]); V = []
        for A in a:
            for R, d in q: V.append([R * np.cos(A + d * TAU / N), R * np.sin(A + d * TAU / N), z])
        i = np.arange(N) * 4; self.skin(V, np.vstack([np.stack([i, i + 1, i + 2], 1), np.stack([i, i + 2, i + 3], 1)]))

    def pinion(self, leaves, m, z0, z1, stuff=STEEL, em=.36):
        r = m * leaves / 2; L = (z1 - z0) * self.zs / U
        for k in range(leaves):
            a = k * TAU / leaves; t = run(L, em); o = 0 * t[:, 0]
            self.put(np.column_stack([o + (r + .12) * np.cos(a), o + (r + .12) * np.sin(a), z0 + (z1 - z0) * t[:, 2] / L]), [0, 0, 1], [np.cos(a), np.sin(a), 0], t, em, stuff, .8, 0.0)
            a += np.pi / leaves; t = run(L, em * .8); o = 0 * t[:, 0]                   # and the floor between two leaves
            self.put(np.column_stack([o + r * .74 * np.cos(a), o + r * .74 * np.sin(a), z0 + (z1 - z0) * t[:, 2] / L]), [0, 0, 1], [np.sin(a), -np.cos(a), 0], t, em * .8, stuff, .8, 0.0); self.hollow()
        for z in (z0, z1): self.face(ring(r * .3, r * .95), z, .30, stuff, order=.8, skin=False)


def ring(r0, r1, at=(0, 0)): return Point(*at).buffer(r1, 48).difference(Point(*at).buffer(r0, 48)) if r0 > 0 else Point(*at).buffer(r1, 48)
def bar(a, b, w): return LineString([a, b]).buffer(w / 2)
def blob(*c): return unary_union([Point(*p).buffer(r, 32) for *p, r in c]).convex_hull
def curve(p, w): return LineString(p).buffer(w / 2)
def arc(c, r, a0, a1, w, n=40): a = np.radians(np.linspace(a0, a1, n)); return LineString(np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)).buffer(w / 2)


# ------------------------------------------------------------ where everything turns

M_BARREL, M_CENTRE, M_THIRD, M_FOURTH, M_WIND, M_MOTION = .187, .151, .138, .110, .210, .192
C = np.zeros(2)
F = np.array([0, -8.8])
def meet(p, a, q, b, side):                          # the point at distance a from p and b from q
    d = np.hypot(*(q - p)); x = (a * a - b * b + d * d) / 2 / d; e = (q - p) / d; h = np.sqrt(a * a - x * x); return p + e * x + side * h * np.array([-e[1], e[0]])
T = meet(C, M_CENTRE * 90 / 2, F, M_THIRD * 68 / 2, 1)
E = F + pol(M_FOURTH * 77 / 2, 199)
LINE = 131                                           # the escapement lies on one straight line: escape wheel, pallets, balance
R_ESC = 2.6; P = E + pol(R_ESC / np.cos(np.pi / 6), LINE); B = P + pol(4.6, LINE)
CROWNWHEEL = np.array([9.7, 0]); BARREL = meet(C, M_BARREL * 96 / 2, CROWNWHEEL, M_WIND * 80 / 2, 1)
STEM_Z = -.125
MINUTE = pol(M_MOTION * 48 / 2, -30.7); _s = M_MOTION * 51 / 2
SETTING = np.array([MINUTE[0] + np.sqrt(_s ** 2 - MINUTE[1] ** 2), 0])
SPRING = dict(r0=1.7, pitch=.5, turns=6.2, wall=7.25)          # the mainspring: mm
CLICK = BARREL + pol(M_WIND * 24 + 2.0, 158)


# ------------------------------------------------------------ the parts, in the order a watchmaker fits them

def wheel(name, N, m, at, z, start, lift, spokes, rim, hub, stuff=BRIGHT, width=.62, em=.36, turn=0.0):
    p = Part(name, start, 1.3, lift, at); root = m * N / 2 - 1.05 * m
    p.face(ring(root - rim, root), z, em, stuff); p.face(ring(0, hub), z, em, stuff)
    p.edge(ring(0, root - rim), z - .006, z + .006, .30, BRIGHT, skin=False)
    for k in range(spokes):                          # crossings: the words run out along each arm
        d = pol(1, turn + 360 * k / spokes); n = np.array([-d[1], d[0]])
        for o in (np.arange(round(width / (em * .9))) + .5) * em * .9 - round(width / (em * .9)) * em * .45:
            p.trace(np.array([d * hub + n * o, d * (root - rim) + n * o]), z, em, stuff, order=k / spokes)
        p.flat(LineString([d * hub * .8, d * (root - rim * .8)]).buffer(width / 2, cap_style="flat"), z)
    p.teeth(N, m, z, stuff)
    return p


def screw(name, at, z, start, lift, face=-1, r=.85, long=.075, stuff=BLUE, group="a"):
    """A slotted screw, head flush with z, facing the way you see it; its thread is one line of letters winding down."""
    p = Part(name, start, .7, lift, at, group); p.back = face < 0; a0 = rng.random() * np.pi; s = np.array([np.cos(a0), np.sin(a0)])
    head = Point(0, 0).buffer(r).difference(LineString([-2 * s, 2 * s]).buffer(.13, cap_style="flat"))
    p.face(head, z + face * .012, .30, stuff, margin=.08); p.edge(Point(0, 0).buffer(r), min(z, z + face * .012), max(z, z + face * .012), .28, stuff, skin=False)
    n = 5; L = n * TAU * .42; t = run(L, .27); a = t[:, 2] / .42; c, q, o = np.cos(a), np.sin(a), 0 * a
    p.put(np.column_stack([.42 * c, .42 * q, z - face * long * t[:, 2] / L]), np.column_stack([-q, c, o]), [0, 0, 1], t, .27, STEEL, .9); p.hollow()
    return p


def jewel(name, at, z, start, lift, r=.62, gold=True, face=-1, group="a"):
    """A ruby bearing pressed into its gold ring."""
    p = Part(name, start, .6, lift, at, group); p.back = face < 0
    p.face(ring(.16, r), z, .27, RUBY, margin=.06)
    if gold: p.face(ring(r + .04, r + .42), z - face * .003, .30, BRIGHT, margin=.05)
    return p


def build():
    disc = Point(0, 0).buffer(17.4, 96)
    # ---- power
    b = Part("barrel", .2, 1.4, -3.3, BARREL); rb = M_BARREL * 84 / 2 - .2
    arms = unary_union([ring(rb - 1.0, rb), ring(0, 1.9)] + [bar((0, 0), pol(rb - .4, 36 + 72 * k), .85) for k in range(5)])
    b.face(arms, -.140, .40, GOLD); b.edge(ring(0, rb - .45), -.212, -.146, .40, GOLD); b.teeth(84, M_BARREL, -.146, GOLD)
    p = Part("mainspring", 1.0, 1.5, -3.8, BARREL)                                # a long blued ribbon, coiled on edge
    # drawn fully wound; watch.py lets it uncoil towards the wall of the barrel. Its length never changes.
    a = np.linspace(0, SPRING["turns"] * TAU, 1600); r = SPRING["r0"] + SPRING["pitch"] * a / TAU
    p.trace(np.stack([r * np.cos(a), r * np.sin(a)], 1), -.176, .42, BLUE, tilt=1.05, order=lambda w: w)
    p = Part("barrel arbor", 1.7, .7, -4.2, BARREL); p.rod(.75, -.31, -.05, .34, STEEL); p.face(ring(0, .8), -.05, .3, STEEL); p.face(ring(.8, 1.6), -.176, .34, STEEL)
    p = Part("barrel cover", 2.0, 1.0, -4.6, BARREL); p.back = True
    p.face(unary_union([ring(rb - 1.5, rb - .55), ring(.85, 2.1)] + [bar(pol(1.9, 72 * k), pol(rb - 1.2, 72 * k), .8) for k in range(5)]), -.214, .38, PALE)

    # ---- the going train
    w = wheel("centre wheel", 80, M_CENTRE, C, -.110, 1.5, -2.2, 5, 1.45, 1.7, width=.95); w.pinion(12, M_BARREL, -.205, -.122); w.rod(.40, -.275, .112, .30, STEEL)
    w = wheel("third wheel", 60, M_THIRD, T, -.166, 2.4, -2.9, 5, 1.15, 1.2); w.pinion(10, M_CENTRE, -.150, -.090); w.rod(.24, -.262, -.02, .26, STEEL)
    w = wheel("fourth wheel", 70, M_FOURTH, F, -.072, 3.2, -1.3, 5, 1.05, 1.1); w.pinion(8, M_THIRD, -.195, -.092); w.rod(.24, -.262, .112, .26, STEEL)

    # ---- the escapement
    e = Part("escape wheel", 4.0, 1.1, -1.9, E); z = -.128
    e.face(ring(R_ESC - 1.12, R_ESC - .62), z, .28, STEEL, margin=.05); e.face(ring(0, .62), z, .28, STEEL, margin=.05)
    for k in range(4): e.trace(np.array([pol(.6, 90 * k), pol(R_ESC - 1.1, 90 * k)]), z, .30, STEEL); e.flat(bar(pol(.5, 90 * k), pol(R_ESC - 1., 90 * k), .26), z)
    for k in range(15):                                                            # club teeth: a leaning arm and a broad boot
        a = LINE - 30 + 24 * k; foot, knee, toe, heel = pol(R_ESC - .72, a - 9), pol(R_ESC - .28, a - 3.2), pol(R_ESC, a), pol(R_ESC - .06, a - 6.5)
        e.flat(Polygon([pol(R_ESC - .72, a - 12), pol(R_ESC - .72, a - 7), knee, toe, heel, pol(R_ESC - .3, a - 7)]).buffer(0), z)
        for q0, q1, em in ((foot, knee, .30), (heel, toe, .27)):
            g = SLIM[rng.integers(len(SLIM))]; d = unit(q1 - q0); m = (q0 + q1) / 2
            e.put([[*m, z]], [[-d[1], d[0], 0]] if em == .30 else [[*d, 0]], [[*d, 0]] if em == .30 else [[-d[1], d[0], 0]], np.array([g], float), em, BRIGHT, k / 15, 0.0)
    e.pinion(7, M_FOURTH, -.112, -.050, em=.30); e.rod(.16, -.262, -.02, .24, STEEL, columns=3)

    d = pol(1, LINE); n = np.array([-d[1], d[0]]); at = lambda u, v: d * u + n * v            # along the lever, and across it
    f = Part("pallet fork", 4.9, 1.0, -2.4, P); z = -.128
    body = unary_union([curve([at(-.72, -1.75), at(-.15, -1.0), at(0, 0), at(-.15, 1.0), at(-.72, 1.75)], .62), bar(at(0, 0), at(2.7, 0), .46), Point(0, 0).buffer(.62),
                        Polygon([at(2.5, -.3), at(3.1, -.85), at(3.75, -.8), at(3.72, -.42), at(3.2, -.28), at(3.2, .28), at(3.72, .42), at(3.75, .8), at(3.1, .85), at(2.5, .3)])])
    f.face(body, z, .27, STEEL, "lines", angle=np.radians(LINE), margin=.06); f.edge(body, z - .012, z + .010, .24, BRIGHT, skin=False)
    for s in (-1, 1):                                                              # the two ruby pallet stones
        c = at(-.75, 1.3 * s); u = at(-.62, 1.0 * -.35 * s); u = u / np.hypot(*u); g = np.array([-u[1], u[0]])
        stone = Polygon([c + u * .28 + g * .2, c - u * .75 + g * .2, c - u * .75 - g * .2, c + u * .28 - g * .2]); f.face(stone, z + .006, .26, RUBY, "lines", angle=np.arctan2(u[1], u[0]), margin=.02, order=.9); f.edge(stone, z - .010, z + .012, .22, RUBY, skin=False)
    f.trace(np.array([at(2.9, 0), at(3.55, 0)]), z - .020, .24, PALE, order=.95)                      # the guard pin
    f.rod(.16, -.205, -.02, .24, STEEL, columns=3)
    bridge = blob((*(P + n * 2.7), .95), (*(P - n * 2.7), .95)); bridge = bridge.union(Point(*P).buffer(1.15))
    p = Part("pallet bridge", 6.0, .8, -2.95); p.slab(bridge, -.166, -.150, .32, ROSE, "lines", angle=np.radians(LINE + 90))
    for s in (-1, 1): screw(f"pallet screw {s}", P + n * 2.7 * s, -.166, 6.6, -3.35, r=.55, long=.05)
    jewel("pallet jewel", P, -.170, 6.5, -3.15, .40, False)

    # ---- the balance
    z = -.190; q = Part("balance", 7.3, 1.2, -4.3, B); rim = 4.75
    q.face(ring(rim - .75, rim), z - .012, .36, GOLD); q.face(ring(rim - .75, rim), z + .012, .36, GOLD); q.edge(ring(rim - .75, rim), z - .012, z + .012, .40, GOLD)
    for k in range(2):
        for o in (-.26, .0, .26): q.trace(np.array([pol(-.0, 0) + pol(o, 90), pol(rim - .75, 180 * k) + pol(o, 90)]), z, .32, GOLD)
    q.flat(bar((-rim + .6, 0), (rim - .6, 0), .8), z); q.face(ring(0, .95), z - .004, .30, GOLD)
    for k in range(16):                                                            # timing screws round the rim
        a = 360 * (k + .5) / 16; c = pol(1, a); g = np.array([-c[1], c[0]])
        for h in range(5):
            b_ = TAU * h / 5; r_ = .30; t = np.array([SLIM[rng.integers(len(SLIM))]], float)
            q.put([[*(c * (rim + .30) + g * r_ * np.cos(b_)), z + r_ * U * np.sin(b_)]], [[*(-g * np.sin(b_)), np.cos(b_)]], [[*c, 0]], t, .36, BRIGHT, a / 360)
        q.flat(Polygon([c * (rim - .1) + g * .28, c * (rim + .55) + g * .28, c * (rim + .55) - g * .28, c * (rim - .1) - g * .28]), z)
    q.rod(.24, -.292, -.02, .26, STEEL)
    ro = Part("roller", 7.0, .8, -3.95, B); ro.face(ring(.2, 1.62), -.152, .30, STEEL); ro.edge(ring(0, 1.62), -.156, -.148, .26, STEEL, skin=False)
    ro.face(ring(.2, .85).difference(Point(*(-d * .95)).buffer(.3)), -.146 + .012, .26, BRIGHT)
    ro.face(Point(*(-d * 1.18)).buffer(.27), -.128, .22, RUBY, margin=.0); ro.edge(Point(*(-d * 1.18)).buffer(.25), -.152, -.126, .22, RUBY, order=.95)
    s = Part("hairspring", 8.2, 1.2, -4.85, B); a = np.linspace(0, 9 * TAU, 1400); r = .75 + 2.75 * a / a[-1]
    s.trace(np.stack([r * np.cos(a), r * np.sin(a)], 1), -.226, .30, BLUE, tilt=.75, order=lambda w: w); s.face(ring(.24, .70), -.224, .26, GOLD, margin=.04)

    # ---- the bridges
    BZ = (-.285, -.240)
    edge = [(-17.6, 5.6), (-9, 4.6), (-3.6, 4.0), (-1.0, 3.2), (2.6, 1.6), (3.6, -1.2), (6.2, -3.0), (10, -3.5), (18, -3.3)]
    top = disc.intersection(Polygon([*edge, (20, 20), (-20, 20)])).buffer(-.9).buffer(.9)
    train = blob((*C, 2.5)).union(blob((*C, 2.3), (*T, 2.6))).union(blob((*T, 2.6), (*F, 2.6), (6.5, -13.4, 2.4))).union(blob((*F, 2.6), (*E, 1.9), (-5.2, -14.2, 1.9))).union(blob((*T, 2.4), (13.4, -7.4, 2.4)))
    train = train.buffer(1.6).buffer(-2.6).buffer(1.0).intersection(disc).difference(top.buffer(.35))
    cock = unary_union([blob((*B, 2.7), (-14.2, .2, 2.3)), blob((-14.6, -.6, 2.4), (-13.9, 2.6, 2.0))]).buffer(1.2).buffer(-1.2).intersection(disc).difference(top.buffer(.35))
    holes = lambda s_, *h: s_.difference(unary_union([Point(*p_).buffer(r_) for p_, r_ in h]))
    p = Part("train bridge", 5.6, 1.6, -5.5); p.slab(holes(train, (C, .95), (T, .85), (F, .85), (E, .75)), *BZ, .38, ROSE, "waves", "back", angle=np.radians(62), trim=PALE)
    p = Part("barrel bridge", 5.0, 1.9, -5.7); p.slab(holes(top, (BARREL, 1.1), (CROWNWHEEL, .8)), *BZ, .38, ROSE, "waves", "back", angle=np.radians(62), trim=PALE)
    p = Part("balance cock", 8.8, 1.2, -5.6); p.slab(holes(cock, (B, 1.35)), *BZ, .38, ROSE, "waves", "back", angle=np.radians(62), trim=PALE)
    for k, c in enumerate(((-13.6, 8.4), (-4.4, 14.9), (14.9, 4.6), (12.9, 10.6))): screw(f"bridge screw {k}", c, -.285, 9.7 + .1 * k, -7.7)
    for k, c in enumerate(((6.8, -13.6), (-5.2, -14.2), (13.5, -7.5))): screw(f"train screw {k}", c, -.285, 10.1 + .1 * k, -7.5)
    screw("cock screw", (-14.4, 1.2), -.285, 10.4, -7.6, r=1.0)
    for nm, c in (("centre", C), ("third", T), ("fourth", F), ("escape", E)): jewel(f"{nm} jewel", c, -.287, 9.3, -6.3, .50 if nm != "centre" else .62)

    # ---- regulator and shock setting, on the cock
    g = Part("regulator", 9.4, .9, -6.2, B); tail = pol(1, 152)
    g.slab(unary_union([ring(1.35, 1.95), bar(tail * 1.7, tail * 5.2, .5), Point(*(tail * 5.2)).buffer(.36), bar(-tail * 1.7, -tail * 2.9, .7)]), -.302, -.290, .30, STEEL, "round", "both")
    g = Part("stud", 9.6, .6, -6.35, B); g.slab(unary_union([ring(1.4, 1.75), blob((*pol(2.0, 232), .45), (*pol(3.4, 232), .5))]), -.318, -.306, .28, PALE); 
    g = Part("shock setting", 9.9, .7, -6.7, B); g.back = True; g.face(ring(.72, 1.15), -.312, .28, BRIGHT); g.face(ring(0, .60), -.309, .26, RUBY, margin=.03)
    for k in range(3):                                                              # the lyre spring that holds the cap jewel
        a = 90 + 120 * k; g.trace(np.array([pol(.95, a - 48), pol(.42, a - 20), pol(.36, a), pol(.42, a + 20), pol(.95, a + 48)]), -.317, .25, GOLD)

    # ---- winding: ratchet, crown wheel, click
    r_ = M_WIND * 48 / 2; p = Part("ratchet wheel", 8.4, 1.4, -6.6, BARREL); p.back = True; sq = box(-.62, -.62, .62, .62)
    open_ = unary_union([ring(r_ - 1.35, r_ - .24), ring(0, 1.75), *[bar(pol(1.5, 36 + 72 * k), pol(r_ - .8, 36 + 72 * k), .82) for k in range(5)]]).buffer(.3).buffer(-.3).difference(sq)      # cut open, so you can watch the mainspring
    p.face(open_, -.304, .34, GOLD); p.bevel(ring(0, r_ - .1), -.302, .34, BRIGHT, -1); p.teeth(48, M_WIND, -.300, BRIGHT, .60); p.edge(ring(0, r_ - .24), -.304, -.292, .3, GOLD, skin=False)
    screw("ratchet screw", BARREL, -.306, 10.5, -7.6, r=1.25)
    r_ = M_WIND * 32 / 2; p = Part("crown wheel", 8.8, 1.1, -6.6, CROWNWHEEL); p.back = True
    p.face(ring(1.3, r_ - .24), -.304, .36, GOLD); p.bevel(ring(1.3, r_ - .1), -.302, .32, BRIGHT, -1); p.teeth(32, M_WIND, -.300, BRIGHT, .60); p.edge(ring(0, r_ - .24), -.304, -.292, .3, GOLD)
    p = Part("crown wheel core", 9.6, .6, -7.1, CROWNWHEEL); p.back = True; p.face(ring(.5, 1.25), -.310, .30, STEEL)
    screw("crown wheel screw", CROWNWHEEL, -.312, 10.6, -7.7, r=.8)
    to = unit(BARREL - CLICK); side = np.array([-to[1], to[0]]); p = Part("click", 9.4, .8, -6.6, CLICK)
    nose = to * (2.0 - .30 * M_WIND) - side * .10
    p.slab(unary_union([Point(0, 0).buffer(.95), Polygon([side * .9, nose + side * .16, nose - side * .16, -side * .8]), blob((0, 0, .7), (*(-to * .5 + side * 1.6), .35))]), -.304, -.292, .30, STEEL, "lines", angle=np.arctan2(to[1], to[0]))
    screw("click screw", CLICK, -.306, 10.7, -7.6, r=.6)
    p = Part("click spring", 9.6, .8, -6.4); foot = CLICK + np.array([-2.6, -3.4])
    w_ = np.array([CLICK - to * .5 + side * 1.9, CLICK - to * 1.7 + side * .8, CLICK - to * 2.3 - side * .6, foot + [-.3, 1.2], foot]); 
    k = np.linspace(0, 1, 40); bez = sum(np.outer(c_ * k ** i * (1 - k) ** (4 - i), w_[i]) for i, c_ in enumerate((1, 4, 6, 4, 1)))
    for o in (-.012, .0): p.trace(bez, -.292 + o, .30, BLUE, tilt=1.1)
    p.slab(Point(*foot).buffer(.8), -.300, -.290, .28, STEEL); screw("click spring screw", foot, -.302, 10.7, -7.5, r=.5)

    # ---- the mainplate, cut away so you can see through it
    A = lambda a_, b_, w_=1.5: bar(a_, b_, w_)
    arms = [A(C, pol(16.5, 146), 1.7), A(C, pol(16.5, 98), 1.7), A(BARREL, pol(16.6, 36)), A(BARREL, C), A(BARREL, pol(16.6, 72)), A(C, T), A(T, F), A(T, pol(16.6, -52)), A(F, pol(16.6, -90)), A(E, pol(16.6, -112), .9), A(P, pol(16.6, 233), .8), A(B, pol(16.6, 196)), A(B, pol(16.6, 224)), A(C, pol(16.5, 178), 1.4)]
    keyless = Polygon([(7.4, 4.0), (9.4, 5.3), (17, 6.2), (17.6, 0), (17, -5.4), (9.4, -4.9), (7.2, -2.4)]).buffer(.6)
    plate = unary_union([ring(15.5, 18.3), *[Point(*c_).buffer(r1) for c_, r1 in ((C, 2.3), (T, 1.75), (F, 1.75), (E, 1.0), (P, .95), (B, 2.4), (BARREL, 2.4), (MINUTE, 1.5))], keyless, A(C, MINUTE), A(MINUTE, (8, -2)), *arms])
    plate = plate.buffer(.9).buffer(-.9).intersection(Point(0, 0).buffer(18.3, 96))
    plate = plate.difference(unary_union([box(12.1, -2.75, 14.0, 2.75), box(9.65, -2.55, 12.1, 2.55), *[Point(*c_).buffer(r1) for c_, r1 in ((C, .95), (T, .55), (F, .75), (E, .5), (P, .5), (B, .9), (BARREL, .95))]]))
    p = Part("mainplate", 4.2, 2.4, 0.0); p.slab(plate, -.046, 0, .44, DEEP, "pearls", "both", side=DEEP, trim=ROSE)
    for k, (c_, r1) in enumerate(((T, .55), (F, .7), (E, .5), (P, .48), (B, .75), (BARREL, .9))): jewel(f"plate jewel {k}", c_, .003, 6.4 + .1 * k, .35, r1 - .06, False, 1)

    # ======== then the movement is turned over: the dial side
    # ---- keyless works: one crown, two jobs
    FX = lambda V: np.column_stack([V[:, 2], V[:, 0], V[:, 1]])
    def lathe(part, x0, x1, r, em, stuff, lengthways=False, order=.5):              # turned on the stem's axis, along x (r in mm)
        r *= part.rs; L = x1 - x0; n = max(3, int(round(TAU * r / (em * .92)))) if lengthways else max(1, int(round(L / (em * .95))))
        for k in range(n):
            if lengthways:
                a_ = k * TAU / n; t = run(L, em); o = 0 * t[:, 0]; part.put(np.column_stack([x0 + t[:, 2], o + r * np.cos(a_), o + r * U * np.sin(a_)]), [1, 0, 0], [0, np.sin(a_), -np.cos(a_)], t, em, stuff, order); part.hollow()
            else:
                t = run(TAU * r, em); a_ = t[:, 2] / r; o = 0 * a_
                part.put(np.column_stack([o + x0 + (k + .5) * L / n, r * np.cos(a_), r * U * np.sin(a_)]), np.column_stack([o, -np.sin(a_), np.cos(a_)]), [1, 0, 0], t, em, stuff, order); part.hollow()
    def cap(part, x, r0, r1, em, stuff):
        r0, r1 = r0 * part.rs, r1 * part.rs
        for r in np.arange(r1 - em * .5, max(r0, .1), -em * .93):
            t = run(TAU * r, em); a_ = t[:, 2] / r; o = 0 * a_
            part.put(np.column_stack([o + x, r * np.cos(a_), r * U * np.sin(a_)]), np.column_stack([o, -np.sin(a_), np.cos(a_)]), np.column_stack([o, np.cos(a_), np.sin(a_)]), t, em, stuff, .8)
    def cogs(part, x, r, N, em, stuff, lean=0.0):                                    # teeth on the end of a pinion, pointing along the stem
        r *= part.rs; a_ = np.arange(N) * TAU / N; g_ = np.array([SLIM[i] for i in rng.integers(len(SLIM), size=N)], float); o = 0 * a_
        part.put(np.column_stack([o + x, r * np.cos(a_), r * U * np.sin(a_)]), np.column_stack([o, -np.sin(a_), np.cos(a_)]), [1, 0, 0], g_, em, stuff, .9, lean)
    p = Part("stem", 14.0, .9, .3, group="b"); p.zs, p.rs = 1.0, .62; lathe(p, 8.6, 12.4, .55, .34, STEEL, True); lathe(p, 12.4, 14.6, .7, .34, STEEL, True); lathe(p, 14.6, 15.4, .45, .30, STEEL); lathe(p, 15.4, 19.8, .75, .34, STEEL)
    p = Part("winding pinion", 14.5, .8, .3, group="b"); p.zs, p.rs = 1.0, .62; lathe(p, 12.45, 13.6, 2.35, .36, STEEL); cap(p, 12.45, .7, 2.35, .34, STEEL); cap(p, 13.6, .7, 2.35, .34, STEEL)
    a_ = np.arange(22) * TAU / 22
    for x_ in (12.8, 13.25): p.put(np.column_stack([0 * a_ + x_, 1.62 * np.cos(a_), 1.62 * U * np.sin(a_)]), [1, 0, 0], np.column_stack([0 * a_, np.cos(a_), np.sin(a_)]), np.array([SLIM[i] for i in rng.integers(len(SLIM), size=22)], float), .5, BRIGHT, .8, 0.0)
    cogs(p, 12.3, 1.5, 14, .42, BRIGHT, .35)
    p = Part("sliding pinion", 14.9, .8, .3, group="b"); p.zs, p.rs = 1.0, .62; lathe(p, 11.3, 12.0, 1.75, .34, STEEL); lathe(p, 10.8, 11.3, 1.05, .30, STEEL); lathe(p, 10.2, 10.8, 1.95, .34, STEEL); cap(p, 10.2, .6, 1.95, .32, STEEL); cap(p, 12.0, .6, 1.75, .32, STEEL)
    cogs(p, 12.1, 1.5, 14, .42, BRIGHT, .35); cogs(p, 10.05, 1.95, 16, .46, BRIGHT)
    p = Part("setting wheel", 15.2, .7, .75, SETTING, "b"); p.teeth(15, M_MOTION, .014, STEEL); p.face(ring(.4, M_MOTION * 7.5 - .22), .014, .30, STEEL); screw("setting wheel screw", SETTING, .018, 16.0, 1.4, 1, .42, .03, group="b")
    L_ = np.array([15.0, 3.6]); p = Part("setting lever", 15.0, .9, .8, L_, "b"); q_ = lambda *v: [np.subtract(x_, L_) for x_ in v]
    p.slab(unary_union([Point(0, 0).buffer(.95), curve(q_((15, 3.6), (15.4, 1.8), (15.0, .3)), .85), curve(q_((15, 3.6), (13.6, 4.4), (12.4, 3.9)), .75)]), .008, .024, .30, STEEL, "lines", angle=1.2); p.rod(.3, .008, .04, .26, STEEL)
    Y_ = np.array([9.2, 4.4]); p = Part("yoke", 15.2, .9, .8, Y_, "b"); q_ = lambda *v: [np.subtract(x_, Y_) for x_ in v]
    p.slab(unary_union([Point(0, 0).buffer(.85), curve(q_((9.2, 4.4), (10.6, 3.2), (11.05, 1.1)), .72), curve(q_((9.2, 4.4), (11.0, 4.9), (12.6, 4.6)), .62)]), .008, .024, .30, STEEL, "lines", angle=-.6)
    p = Part("yoke spring", 15.5, .8, 1.0, group="b"); k = np.linspace(0, 1, 40)[:, None]; a0, a1, a2, a3 = map(np.array, ((7.9, -4.0), (6.9, -.5), (7.2, 2.2), (9.6, 3.3)))
    p.trace((1-k)**3*a0+3*(1-k)**2*k*a1+3*(1-k)*k*k*a2+k**3*a3, .020, .32, BLUE, tilt=1.0)
    p = Part("setting spring", 15.6, .9, 1.1, group="b"); p.slab(unary_union([blob((9.4, -4.0, .95), (15.6, -4.1, 1.0)), curve([(15.8, -3.6), (17.0, -.8), (16.6, 1.8), (15.3, 3.2)], .5)]), .012, .028, .32, GOLD, "lines", angle=0)
    for k, c_ in enumerate(((9.5, -4.0), (15.6, -4.1))): screw(f"setting spring screw {k}", c_, .030, 16.3, 1.7, 1, .55, .035, group="b")
    screw("setting lever screw", L_, .042, 16.2, 1.6, 1, .6, .04, group="b"); screw("yoke screw", Y_, .026, 16.2, 1.5, 1, .5, .035, group="b")

    # ---- motion works: one turn an hour becomes one turn in twelve
    p = Part("cannon pinion", 15.4, .9, .9, C, "b"); p.pinion(12, M_MOTION, .008, .030, em=.34); p.rod(.62, .030, .128, .30, STEEL)
    r_ = M_MOTION * 18; p = Part("minute wheel", 15.8, 1.0, 1.3, MINUTE, "b"); p.face(unary_union([ring(r_ - 1.3, r_ - .2), ring(0, 1.15), *[bar((0, 0), pol(r_ - .5, 60 * k), .6) for k in range(3)], *[bar((0, 0), -pol(r_ - .5, 60 * k), .6) for k in range(3)]]), .020, .34, BRIGHT); p.teeth(36, M_MOTION, .020, BRIGHT); p.pinion(10, M_MOTION, .034, .062, em=.30)
    r_ = M_MOTION * 20; p = Part("hour wheel", 16.2, 1.0, 1.9, C, "b"); p.face(unary_union([ring(r_ - 1.3, r_ - .2), ring(.9, 1.6), *[bar(pol(1.2, 60 * k), pol(r_ - .5, 60 * k), .6) for k in range(6)]]), .050, .34, BRIGHT); p.teeth(40, M_MOTION, .050, BRIGHT); p.rod(1.0, .050, .098, .30, GOLD)

    # ---- dial and hands
    d_in, d_out = 13.9, 18.65
    p = Part("dial", 16.8, 1.7, 2.8, group="b"); full = ring(d_in, d_out)
    marks = [LineString([pol(14.75, 90 - 30 * h + e_), pol(17.05, 90 - 30 * h + e_)]).buffer(.36, cap_style="flat") for h in range(12) for e_ in ((-1.5, 1.5) if h == 0 else (0,))]
    p.face(full.difference(unary_union(marks).buffer(.03)), .080, .33, PALE, skin=False, margin=.05); p.flat(full, .076); p.edge(full, .062, .078, .33, GOLD, skin=False)
    for h in range(12):
        for e_ in ((-1.5, 1.5) if h == 0 else (0,)):                                  # applied markers: a slim gold bar, its letters running outward
            a_ = 90 - 30 * h + e_; c_ = pol(1, a_); g_ = np.array([-c_[1], c_[0]])
            for o in (-.24, .0, .24): p.trace(np.array([c_ * 14.7 + g_ * o, c_ * 17.1 + g_ * o]), .092, .31, BRIGHT, order=h / 12)
    for k in range(60):                                                              # the minute track: one small letter a minute
        c_ = pol(1, 90 - 6 * k); t = np.array([SLIM[rng.integers(len(SLIM))]], float); p.put([[*(c_ * 17.95), .086]], [[c_[1], -c_[0], 0]], [[*c_, 0]], t, .52, GOLD, k / 60, 0.0)
    p = Part("small dial", 17.6, 1.0, 2.8, F, "b"); p.face(ring(2.55, 3.55), .080, .28, PALE); p.face(ring(3.58, 3.95), .083, .34, GOLD, margin=.02); p.face(box(-.7, -5.2, .7, -3.8), .079, .34, PALE, "lines")
    for k in range(12): c_ = pol(1, 30 * k); p.put([[*(c_ * 3.05), .084]], [[c_[1], -c_[0], 0]], [[*c_, 0]], np.array([SLIM[5]], float), .5, DARK, k / 12, 0.0)

    def hand(name, start, lift, z, y0, y1, w0, w1, hub, stuff=HANDS, at=C, em=.36):   # a dauphine hand: two polished slopes meeting on a ridge
        p = Part(name, start, .9, lift, at, "b"); mid = y0 + (y1 - y0) * .26
        for s_ in (-1, 1):
            half = Polygon([(0, y0), (s_ * w0, mid), (s_ * w1, y1 - .8), (0, y1)]).buffer(0); n0 = len(p.rows)
            p.face(half, z, em, stuff, "lines", angle=np.pi / 2, margin=.05, skin=False, order=lambda w_: w_)
            for r in p.rows[n0:]: r[:, 8:11] = unit(np.column_stack([np.sign(r[:, 8]) * .86, 0 * r[:, 8], -s_ * .5 * np.sign(r[:, 8])]))
            p.flat(half, z - .003)
        p.face(ring(.3, hub), z + .004, .30, stuff); p.edge(ring(0, hub), z - .004, z + .004, .26, stuff, skin=False)
        return p
    hand("hour hand", 18.0, 3.6, .104, -2.0, 9.6, 1.20, .62, 1.45); hand("minute hand", 18.4, 4.1, .124, -2.6, 15.2, 1.02, .46, 1.15)
    p = Part("hand cap", 18.9, .5, 4.4, C, "b"); p.face(ring(0, .5), .134, .28, RUBY, margin=.04)
    p = Part("seconds hand", 18.7, .7, 3.9, F, "b"); p.trace(np.array([[0, -1.2], [0, 3.3]]), .100, .34, BLUE); p.trace(np.array([[.14, -1.2], [.14, .8]]), .100, .30, BLUE); p.flat(box(-.14, -1.2, .14, 3.3), .097); p.face(ring(0, .5), .104, .26, BLUE)

    # ---- the case
    zb, zt = -.345, .085; mid_ = Point(0, 0).buffer(19.55, 128); p = Part("case", 17.2, 2.2, -8.3, group="c")
    p.edge(mid_, zb, zt, .44, GOLD); p.edge(Point(0, 0).buffer(18.75, 96), zb + .02, zt - .01, .60, DEEP); p.face(ring(18.8, 19.5), zt, .50, BRIGHT, skin=False)
    def tuck(xy, z):                                                                 # the flank curves in towards the wrist, which is what makes a case look thin
        f_ = 1 - 1.35 / 19.55 * np.clip((zt * THIN - z) / ((zt - zb) * THIN), 0, 1)[:, None] ** 2; return xy * f_
    for w in p.rows: w[:, 1:3] = tuck(w[:, 1:3], w[:, 3])
    for v in p.V: v[:, :2] = tuck(v[:, :2], v[:, 2])
    for sx in (-1, 1):
        for sy in (-1, 1):                                                           # four lugs, sloping down towards the wrist
            prof = lambda y: zt - .03 - .85 * np.maximum(0, (y - 19.0) * U) ** 2 * 2.6
            y = np.linspace(17.6, 25.2, 16); hw = .88 - .20 * (y - 17.6) / 7.6; X = sx * 8.35
            for o in np.arange(-.66, .70, .44):
                for dz_, st, tl in ((0, GOLD if abs(o) < .6 else BRIGHT, 0), (-.10, DEEP, 0)):
                    t = run(7.2, .50); yy = 17.8 + t[:, 2]; ok = np.abs(o) < np.interp(yy, y, hw); t, yy = t[ok], yy[ok]; sl = (prof(yy + .1) - prof(yy)) / (.1 * U)
                    p.put(np.column_stack([0 * yy + X + o, sy * yy, prof(yy) + dz_]), np.column_stack([0 * yy, 0 * yy + sy, sl]), [-1, 0, 0], t, .50, st, .5)
            for e_ in (-1, 1):
                for h_ in (.03, .075): t = run(7.2, .50); yy = 17.8 + t[:, 2]; sl = (prof(yy + .1) - prof(yy)) / (.1 * U); p.put(np.column_stack([X + e_ * np.interp(yy, y, hw), sy * yy, prof(yy) - h_]), np.column_stack([0 * yy, 0 * yy + sy, sl]), [0, 0, 1], t, .50, GOLD, .5)
            V = np.concatenate([np.column_stack([X + e_ * hw * .96, sy * y, prof(y) + q_]) for e_, q_ in ((-1, -.004), (1, -.004), (1, -.10), (-1, -.10))]); i = np.arange(15); tr = []
            for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)): a_, b_ = a_ * 16, b_ * 16; tr += [np.stack([i + a_, i + a_ + 1, i + b_], 1), np.stack([i + a_ + 1, i + b_ + 1, i + b_], 1)]
            p.skin(V, np.vstack(tr))
    p = Part("crown", 18.2, .9, .3, group="c"); p.zs, p.rs = 1.0, .66; lathe(p, 20.2, 22.6, 2.9, .46, GOLD, True)
    a_ = np.arange(24) * TAU / 24                                                     # fluted
    for x_ in (20.6, 21.15, 21.7, 22.25): p.put(np.column_stack([0 * a_ + x_, 2.03 * np.cos(a_), 2.03 * U * np.sin(a_)]), [1, 0, 0], np.column_stack([0 * a_, np.cos(a_), np.sin(a_)]), np.array([SLIM[i] for i in rng.integers(len(SLIM), size=24)], float), .54, BRIGHT, .7, 0.0)
    cap(p, 22.65, 0, 2.85, .44, GOLD); cap(p, 20.2, .8, 2.85, .5, DEEP); lathe(p, 19.4, 20.2, 1.5, .4, GOLD)
    for k in range(2): 
        q_ = np.array([16.9 * np.cos(2.6 + 3.6 * k), 16.9 * np.sin(2.6 + 3.6 * k)]); p = Part(f"case clamp {k}", 13.0, .6, -6.6); p.slab(blob((*q_, 1.0), (*(q_ * 1.06), 1.0)), -.302, -.290, .30, STEEL); screw(f"clamp screw {k}", q_, -.304, 13.4, -7.6, r=.65)
    p = Part("bezel", 18.8, 1.7, 5.3, group="c")
    for k in range(9):                                                              # a rounded ring: letters turn all the way over it
        f_ = np.pi * 1.06 * k / 8 - .1; R_ = 19.32 + .72 * np.cos(f_); z_ = .088 + 1.25 * U * np.sin(f_); a_ = -np.linspace(0, TAU, 400) + rng.random() * 6; n0 = len(p.rows)
        p.trace(R_ * np.stack([np.cos(a_), np.sin(a_)], 1), z_, .38, PALE if k == 6 else GOLD, tilt=0)
        for r in p.rows[n0:]: c_, s_ = r[:, 1] / np.hypot(r[:, 1], r[:, 2]), r[:, 2] / np.hypot(r[:, 1], r[:, 2]); r[:, 8:11] = np.column_stack([c_ * np.sin(f_), s_ * np.sin(f_), 0 * c_ - np.cos(f_)])
    a_ = np.linspace(0, TAU, 129); fs = np.linspace(-.1, np.pi, 9); V = np.concatenate([np.column_stack([(19.32 + .66 * np.cos(f_)) * np.cos(a_), (19.32 + .66 * np.cos(f_)) * np.sin(a_), 0 * a_ + .088 + 1.15 * U * np.sin(f_)]) for f_ in fs])
    i, j = (g_.ravel() for g_ in np.meshgrid(np.arange(8), np.arange(128), indexing="ij")); o = i * 129 + j; p.skin(V, np.vstack([np.stack([o, o + 1, o + 129], 1), np.stack([o + 1, o + 130, o + 129], 1)]))
    p = Part("crystal", 19.8, .9, 6.1, group="c"); p.trace(18.55 * np.stack([np.cos(-a_), np.sin(-a_)], 1), .150, .36, GLASS, tilt=.7)
    for r, a0, a1 in ((15.4, 112, 158), (14.6, 118, 150), (15.4, 292, 322)): k = np.radians(np.linspace(a1, a0, 40)); p.trace(r * np.stack([np.cos(k), np.sin(k)], 1), .158, .34, GLASS)
    p = Part("caseback", 19.4, 1.4, -10.2, group="c"); p.slab(ring(16.3, 18.25), -.372, -.350, .50, GOLD, "round", "back")
    for k in range(6): screw(f"caseback screw {k}", pol(17.35, 30 + 60 * k), -.374, 20.0 + .08 * k, -11.0, r=.7, stuff=STEEL, group="c")
    p = Part("caseback glass", 19.9, .8, -10.7, group="c"); p.trace(16.1 * np.stack([np.cos(-a_), np.sin(-a_)], 1), -.368, .36, GLASS, tilt=-.7)

    # ---- strap: dark leather, gold thread, gold buckle
    for name, sg in (("strap top", 1), ("strap bottom", -1)):
        p = Part(name, 22.0, 1.7, -3.0, group="c"); p.zs = 1.0; wide = lambda y: 7.0 - 1.0 * np.clip((y - 20) / 26, 0, 1)
        zc = lambda y: -.050 - .34 * np.maximum(0, (y - 20.6) * U) ** 2 + .022 * np.exp(-((y - 23.4) / 2.2) ** 2)
        for y in np.arange(20.6, 56, .43):
            w_ = wide(y); t = run(2 * w_, .45); x_ = t[:, 2] - w_; gone = np.clip((y - 40) / 15, 0, 1) ** 1.3; k_ = rng.random(len(t)) > gone; t, x_ = t[k_], x_[k_]
            if not len(t): continue
            x_ = x_ + rng.normal(0, 1, len(t)) * gone * 1.5; o = 0 * x_; sl = (zc(y + .1) - zc(y)) / (.1 * U)
            p.put(np.column_stack([x_, o + sg * (y + rng.normal(0, 1, len(t)) * gone * 1.6), zc(y) + rng.normal(0, .06, len(t)) * gone]), [1, 0, 0], np.column_stack([o, o + 1, o + sg * sl]), t, .45, LEATHER, (y - 20) / 36)
        for e_ in (-1, 1):                                                            # saddle stitching: slanted gold letters
            y = np.arange(21.4, 44, .80); sl = (zc(y + .1) - zc(y)) / (.1 * U); t = np.array([SLIM[i] for i in rng.integers(len(SLIM), size=len(y))], float)
            p.put(np.column_stack([e_ * (wide(y) - .95), sg * y, zc(y) + .010]), [.75, .66, 0], [-.66, .75, 0], t, .62, THREAD, (y - 20) / 36)
        y = np.linspace(19.9, 43, 28); w_ = wide(y); i = np.arange(27)
        p.skin(np.concatenate([np.column_stack([-w_, sg * y, zc(y) - .004]), np.column_stack([w_, sg * y, zc(y) - .004])]), np.vstack([np.stack([i, i + 1, i + 28], 1), np.stack([i + 1, i + 29, i + 28], 1)]))
        bar_ = Part(f"spring bar {'top' if sg > 0 else 'bottom'}", 21.6, .6, -8.3, group="c"); bar_.zs, bar_.rs = 1.0, .8; lathe(bar_, -7.3, 7.3, .5, .36, GOLD, True); bar_.at = np.array([0, sg * 22.9])
    return PARTS


if __name__ == "__main__":
    build(); rows = np.concatenate([r for p in PARTS for r in p.rows]).astype(np.float32)
    V, Tr, k = [], [], 0
    for p in PARTS:
        if not p.V: continue
        v = np.concatenate(p.V); V.append(np.column_stack([v, np.full(len(v), p.id)])); Tr.append(np.concatenate(p.T) + k); k += len(v)
    V, Tr = np.concatenate(V).astype(np.float32), np.concatenate(Tr).astype(np.uint32)
    meta = [dict(name=p.name, start=p.start, length=p.length, lift=p.lift, at=[float(x) * U for x in p.at], group=p.group) for p in PARTS]
    line = float(np.radians(LINE)); al = lambda a, b: float(np.arctan2(*(b - a)[::-1]))
    gear = dict(line=line, fourth_escape=al(F, E), third_fourth=al(T, F), centre_third=al(C, T), barrel_centre=al(BARREL, C), cannon_minute=al(C, MINUTE), minute_hour=al(MINUTE, C), minute_setting=al(MINUTE, SETTING), crown_ratchet=al(CROWNWHEEL, BARREL), stem_z=STEM_Z * THIN, spring=[SPRING['r0'] * U, SPRING['pitch'] * U, (SPRING['r0'] + SPRING['pitch'] * SPRING['turns']) * U, SPRING['wall'] * U])
    np.savez_compressed(HERE / "movement.npz", rows=rows[:, :16].astype(np.float32), V=V, T=Tr, meta=json.dumps(meta), gear=json.dumps(gear))
    print("parts", len(PARTS), "letters", len(rows), "triangles", len(Tr), "MB", round((HERE / "movement.npz").stat().st_size / 1e6, 2))
    from collections import Counter
    print(sorted(((len(np.concatenate(p.rows)), p.name) for p in PARTS if p.rows), reverse=True)[:14])
