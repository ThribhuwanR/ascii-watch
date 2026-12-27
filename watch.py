"""A mechanical watch made of the word "time" in 26 languages. Nothing but letters, drawn live, and it runs.

    drag            turn it                  space   take it apart / put it back
    scroll          zoom                     R       build it again
    F               full screen              Esc     quit
"""
import ctypes, json, sys, time
from pathlib import Path
import numpy as np
import glfw
import OpenGL
OpenGL.ERROR_CHECKING = "--check" in sys.argv
from OpenGL.GL import *
from OpenGL.GL import shaders

_npz = np.load(Path(__file__).parent / "letters.npz")
SHEET, PHRASES, DIGITS = _npz["sheet"], json.loads(str(_npz["phrases"])), _npz["digits"]
GLYPHS = [(t, a) for p in PHRASES for t, a in p if t >= 0]
rng = np.random.default_rng(1010)
TAU = 2 * np.pi


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


# ------------------------------------------------------------ materials

BRASS, PLATE, STEEL, ROSE, DIAL, BLUE, STRAP, RUBY, GILT, STITCH, HAND = range(11)
#            colour               how metallic, how tight the shine
STUFF = [((1.00, .70, .26), .95, 26), ((.27, .17, .10), .50, 12), ((.92, .94, 1.0), 1.0, 34), ((1.00, .55, .30), 1.0, 30), ((.50, .51, .56), .42, 14),
         ((.34, .62, 1.0), 1.1, 30), ((.17, .25, .47), .22, 5), ((1.0, .12, .22), 1.2, 40), ((1.00, .78, .36), 1.1, 24), ((.62, .70, .92), .2, 8), ((1.30, 1.30, 1.26), 1.2, 16)]


# ------------------------------------------------------------ building with letters

class Part:
    """A rigid piece of the watch: its letters, and an invisible skin that hides what is behind it."""
    all = []

    def __init__(self, name, start, length, lift, at=(0, 0)):
        self.name, self.start, self.length, self.lift, self.at = name, start, length, lift, np.array([*at, 0.])
        self.id, self.rows, self.V, self.T = len(Part.all), [], [], []
        Part.all.append(self)

    def put(self, p, along, up, tile, width, em, stuff, order, lean=None):
        """Letters at p. order (0..1) says when in the part's turn each one arrives."""
        n = len(p)
        if not n: return
        full = lambda v: np.broadcast_to(v, (n,)).astype(float)
        lean = rng.normal(0, .05, n) if lean is None else full(lean)
        self.rows.append(np.column_stack([full(self.id), p, along, full(em), up, full(tile), full(width), full(order), full(stuff), lean, rng.random((n, 4))]))

    def skin(self, V, T):
        self.T.append(np.asarray(T) + sum(map(len, self.V))); self.V.append(np.asarray(V, float))

    # --- shapes

    def disc(self, stuff, em, radii, z, keep=None, face=1):
        """Text running round in circles, read clockwise."""
        for r in radii:
            t = np.array(list(run(TAU * r, em)))
            a = np.pi / 2 - t[:, 2] / r - rng.random() * TAU
            if keep is not None:
                ok = keep(r, a); t, a = t[ok], a[ok]
            c, s = np.cos(a), np.sin(a); o = 0 * a
            self.put(np.stack([r * c, r * s, o + z], 1), np.stack([s, -c, o], 1) * face, np.stack([c, s, o], 1), t[:, 0], t[:, 1], em, stuff, sweep(a))

    def disc_skin(self, r0, r1, z, keep=None, na=96, nr=6):
        A, R = np.meshgrid(np.linspace(0, TAU, na + 1), np.linspace(r0, r1, nr + 1))
        V = np.stack([R * np.cos(A), R * np.sin(A), 0 * A + z], -1).reshape(-1, 3)
        i, j = np.meshgrid(np.arange(nr), np.arange(na), indexing="ij"); i, j = i.ravel(), j.ravel()
        if keep is not None:
            ok = keep((r0 + (i + .5) * (r1 - r0) / nr), (j + .5) * TAU / na); i, j = i[ok], j[ok]
        a = i * (na + 1) + j
        self.skin(V, np.concatenate([np.stack([a, a + 1, a + na + 1], 1), np.stack([a + 1, a + na + 2, a + na + 1], 1)]))

    def wall(self, stuff, em, r, z0, z1, keep=None, skin=True, frame=np.eye(3), at=(0, 0, 0)):
        n = max(1, int(round((z1 - z0) / (em * .96))))
        for z in z0 + (np.arange(n) + .5) * (z1 - z0) / n:
            t = np.array(list(run(TAU * r, em))); a = t[:, 2] / r + rng.random() * TAU
            c, s, o = np.cos(a), np.sin(a), 0 * a
            if keep is not None:
                ok = keep(z, a); t, a, c, s, o = t[ok], a[ok], c[ok], s[ok], o[ok]
            self.put(np.stack([r * c, r * s, o + z], 1) @ frame.T + at, np.stack([-s, c, o], 1) @ frame.T, np.stack([o, o, o + 1], 1) @ frame.T, t[:, 0], t[:, 1], em, stuff, sweep(a))
        if skin:
            a = np.linspace(0, TAU, 97); q = r - .004
            V = np.concatenate([np.stack([q * np.cos(a), q * np.sin(a), 0 * a + z], 1) for z in (z0, z1)]) @ frame.T + at
            i = np.arange(96); self.skin(V, np.concatenate([np.stack([i, i + 1, i + 97], 1), np.stack([i + 1, i + 98, i + 97], 1)]))

    def torus(self, stuff, em, R, r, z, squash=1.0):
        n = int(TAU * r / (em * .97))
        for k in range(n):
            f = (k + .5) * TAU / n; q = R + r * np.cos(f)
            t = np.array(list(run(TAU * q, em))); a = np.pi / 2 - t[:, 2] / q - rng.random() * TAU
            c, s, o = np.cos(a), np.sin(a), 0 * a
            nrm = np.stack([np.cos(f) * c, np.cos(f) * s, o + np.sin(f)], 1); al = np.stack([s, -c, o], 1)
            self.put(np.stack([q * c, q * s, o + z + r * squash * np.sin(f)], 1), al, np.cross(nrm, al), t[:, 0], t[:, 1], em, stuff, sweep(a))
        A, B = np.meshgrid(np.linspace(0, TAU, 129), np.linspace(0, TAU, 13)); q = R + (r - .006) * np.cos(B)
        V = np.stack([q * np.cos(A), q * np.sin(A), z + (r - .006) * squash * np.sin(B)], -1).reshape(-1, 3)
        i, j = (g.ravel() for g in np.meshgrid(np.arange(12), np.arange(128), indexing="ij")); a = i * 129 + j
        self.skin(V, np.concatenate([np.stack([a, a + 1, a + 129], 1), np.stack([a + 1, a + 130, a + 129], 1)]))

    def blade(self, stuff, em, y0, y1, half, z, angle=0.0, skin=True):
        """A hand, a spoke, a lug: lines of text running along a tapering bar. angle turns it clockwise from 12."""
        c, s = np.cos(-angle), np.sin(-angle); M = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        w = max(half(y) for y in np.linspace(y0, y1, 9)); n = max(1, int(round(2 * w / (em * .94))))
        zf = z if callable(z) else (lambda y: z + 0 * y)
        for x in (np.arange(n) + .5) * 2 * w / n - w:
            t = np.array(list(run(y1 - y0, em))); y = y0 + t[:, 2]
            ok = np.array([abs(x) < half(v) for v in y]); t, y = t[ok], y[ok]
            if not len(y): continue
            o = 0 * y; dz = (zf(y + .01) - zf(y)) / .01; al = unit(np.stack([o, o + 1, dz], 1))
            self.put(np.stack([o + x, y, zf(y)], 1) @ M.T, al @ M.T, np.stack([o - 1, o, o], 1) @ M.T, t[:, 0], t[:, 1], em, stuff, (y - y0) / (y1 - y0))
        if skin:
            y = np.linspace(y0, y1, 13); h = np.array([half(v) for v in y])
            V = np.concatenate([np.stack([-h, y, zf(y) - .003], 1), np.stack([h, y, zf(y) - .003], 1)]) @ M.T
            i = np.arange(12); self.skin(V, np.concatenate([np.stack([i, i + 1, i + 13], 1), np.stack([i + 1, i + 14, i + 13], 1)]))

    def glyph(self, stuff, em, p, tile, width, order=.5, up=(0, 1, 0), along=(1, 0, 0)):
        self.put(np.array([p], float), np.array([along], float), np.array([up], float), tile, width, em, stuff, order, 0.0)


def sweep(a):
    """Clockwise from 12, the way everything on a watch is drawn."""
    return ((np.pi / 2 - a) % TAU) / TAU


def run(length, em):
    """Words end to end, spaced to fill a line exactly. (tile, width, where)"""
    size = lambda p: sum(a for _, a in p) * em
    gap, line, left = .32 * em, [], length
    while True:
        p = PHRASES[rng.integers(len(PHRASES))]
        if size(p) + gap > left:
            fits = [q for q in PHRASES if size(q) + gap <= left]
            if not fits: break
            p = fits[rng.integers(len(fits))]
        line.append(p); left -= size(p) + gap
    if not line:
        t, a = GLYPHS[rng.integers(len(GLYPHS))]
        yield t, a, length / 2
        return
    gap += left / len(line); x = gap / 2
    for p in line:
        for t, a in p:
            yield t, a, x + a * em / 2
            x += a * em
        x += gap


# ------------------------------------------------------------ the movement: a real going train

M = .038                                    # tooth size, shared by every wheel, so they mesh


class Wheel:
    def __init__(self, name, teeth, at, z, start, lift, drives=None, stuff=BRASS, spokes=5, pinion=8, pz=None):
        self.N, self.z, self.pinion = teeth, z, pinion
        self.part = p = Part(name, start, 1.25, lift, at)
        r, em = M * teeth / 2, .0190
        root, tip, inner, hub = r - 1.1 * M, r + .95 * M, r - 1.1 * M - .066, .070
        def solid(q, a):
            q, a = np.broadcast_arrays(np.asarray(q, float), a)
            arm = np.abs((a * spokes / TAU + .5) % 1 - .5) * TAU / spokes * q < .027
            tooth = np.abs((a * teeth / TAU + .5) % 1 - .5) < .285 - .115 * (q - root) / (tip - root)
            return (q < hub) | ((q >= inner) & (q <= root)) | ((q > hub) & (q < inner) & arm) | ((q > root) & (q <= tip) & tooth)
        p.disc(stuff, em, np.arange(tip - em * .42, .02, -em * .93), z, solid); p.disc_skin(0, tip, z - .004, solid, teeth * 12, 30)
        p.wall(stuff, .022, root, z - .050, z - .006, skin=False)
        if pinion:                          # the small steel wheel on the same shaft, driven by the wheel before
            pr = M * pinion / 2; pz = z - .06 if pz is None else pz
            ptooth = lambda q, a: (q < pr - .02) | (np.abs((a * pinion / TAU + .5) % 1 - .5) < .27)
            p.disc(STEEL, .019, np.arange(pr + .022, .03, -.0178), pz, ptooth)
            p.disc_skin(0, pr + .03, pz - .004, ptooth, pinion * 12, 8)
        p.disc(STEEL, .020, (.050, .031), z + .006); p.disc_skin(0, .058, z + .003, None, 24, 1)
        p.disc(RUBY, .020, (.013,), z + .010)
        self.at, self.phase = np.array(at, float), 0.0


def polar(d, deg):
    a = np.radians(deg); return np.array([d * np.cos(a), d * np.sin(a)])


gap = lambda big, small: M * (big + small) / 2
P_CENTRE = np.zeros(2)
P_BARREL = polar(gap(18, 8), 137)
P_THIRD = polar(gap(18, 8), -56)
P_FOURTH = P_THIRD + polar(gap(16, 8), 197)
P_ESCAPE = P_FOURTH + polar(gap(15, 8), 157)
P_BALANCE = np.array([.415, .385])


def build():
    plate = Part("plate", 5.2, 1.6, -1.12)
    plate.disc(PLATE, .032, np.arange(.915, .04, -.0305), -.30); plate.disc_skin(0, .93, -.304)
    for a, b in ((P_BARREL, .05), (P_THIRD, .04), (P_FOURTH, .04), (P_ESCAPE, .035), (P_BALANCE, .05)):
        for q in np.arange(b + .02, .02, -.02):
            t = np.array(list(run(TAU * q, .021))); an = t[:, 2] / q
            plate.put(np.stack([a[0] + q * np.cos(an), a[1] + q * np.sin(an), 0 * an - .296], 1), np.stack([np.sin(an), -np.cos(an), 0 * an], 1), np.stack([np.cos(an), np.sin(an), 0 * an], 1), t[:, 0], t[:, 1], .021, GILT, .9)

    W = dict(
        barrel=Wheel("barrel", 18, P_BARREL, -.21, .2, -.78, spokes=6, pinion=0),
        centre=Wheel("centre", 18, P_CENTRE, -.145, 1.1, -.46),
        third=Wheel("third", 16, P_THIRD, -.085, 2.0, -.16),
        fourth=Wheel("fourth", 15, P_FOURTH, -.025, 2.9, .12),
        escape=Wheel("escape", 12, P_ESCAPE, -.085, 3.7, .12, stuff=STEEL, spokes=4, pz=-.025))

    bal = Part("balance", 4.6, 1.0, .40, P_BALANCE)
    rim = lambda q, a: (np.asarray(q) > .205) | (np.asarray(q) < .035) | (np.abs(np.asarray(q) * np.sin(a)) < .017)
    bal.disc(GILT, .025, np.arange(.248, .02, -.0235), .0, rim); bal.disc_skin(0, .26, -.004, rim, 72, 16); bal.wall(GILT, .025, .262, -.03, .02, skin=False)
    for k in range(10):
        a = (k + .5) * TAU / 10; t, w = GLYPHS[rng.integers(len(GLYPHS))]
        bal.glyph(STEEL, .036 if w < 1 else .036 / w, (.278 * np.cos(a), .278 * np.sin(a), -.005), t, w, .8, (np.cos(a), np.sin(a), 0), (np.sin(a), -np.cos(a), 0))
    spring = Part("spring", 5.1, 1.2, .52, P_BALANCE)
    a = np.linspace(0, 5 * TAU, 900); r = .035 + .150 * a / a[-1]; L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r * np.cos(a)), np.diff(r * np.sin(a))))])
    t = np.array(list(run(L[-1], .021))); an = np.interp(t[:, 2], L, a); q = np.interp(t[:, 2], L, r); c, s, o = np.cos(an), np.sin(an), 0 * an
    spring.put(np.stack([q * c, q * s, o + .035], 1), np.stack([s, -c, o], 1), np.stack([c, s, o], 1), t[:, 0], t[:, 1], .021, BLUE, an / an.max())
    spring.disc(STEEL, .020, (.022,), .04); spring.glyph(RUBY, .034, (0, 0, .045), *GLYPHS[3])

    case = Part("case", 6.0, 1.7, -1.12)
    case.wall(ROSE, .0290, .955, -.30, .075)
    lug = lambda y: .058 - .012 * (y - .86) / .36
    for sx in (-1, 1):
        for sy in (0, np.pi):
            for z0, st in ((.055, ROSE), (-.05, ROSE)):
                side = Part.blade; M_ = np.array([sx * .405, 0, 0])
                n0 = len(case.rows); v0 = len(case.V)
                case.blade(st, .0255, .86, 1.24, lug, lambda y, z0=z0: z0 - .9 * np.maximum(0, y - .95) ** 2, sy)
                for r_ in case.rows[n0:]: r_[:, 1:4] += M_
                for k in range(v0, len(case.V)): case.V[k] = case.V[k] + M_
    crown = Part("crown", 9.6, .8, -1.12)
    F = np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]])          # its axis lies along x
    crown.wall(ROSE, .030, .072, .985, 1.10, frame=F); crown.wall(STEEL, .024, .034, .955, .99, frame=F, skin=False)
    for q in (.056, .032, .012):
        t = np.array(list(run(TAU * q, .024))); an = t[:, 2] / q
        crown.put(np.stack([0 * an + 1.102, q * np.cos(an), q * np.sin(an)], 1), np.stack([0 * an, np.sin(an), -np.cos(an)], 1), np.stack([0 * an, np.cos(an), np.sin(an)], 1), t[:, 0], t[:, 1], .024, ROSE, .9)

    dial = Part("dial", 7.0, 1.6, .84)
    sub = lambda x, y, g: np.hypot(x - P_FOURTH[0], y - P_FOURTH[1]) > g
    ring = lambda q, a: sub(q * np.cos(a), q * np.sin(a), .176)
    nums = [(12 if h == 0 else h, polar(.745, 90 - 30 * h)) for h in range(12)]
    def clear(q, a):
        x, y = q * np.cos(a), q * np.sin(a); ok = ring(q, a)
        for h, n in nums:
            if not sub(n[0], n[1], .228): continue
            ok &= (np.abs(x - n[0]) > (.082 if h > 9 else .052)) | (np.abs(y - n[1]) > .066)
        return ok
    dial.disc(DIAL, .0240, np.arange(.900, .575, -.0226), .06, clear); dial.disc_skin(.565, .915, .056, ring, 240, 12)
    dial.wall(GILT, .022, .565, .030, .062, keep=lambda z, a: ring(.565, a), skin=False); dial.disc(GILT, .022, (.560,), .062, ring)
    for h, n in nums:
        if not sub(n[0], n[1], .228): continue
        d = str(h); e = .155
        for k, ch in enumerate(d):
            dial.glyph(GILT, e, (n[0] + (k - (len(d) - 1) / 2) * e * .56, n[1] - .004, .068), DIGITS[int(ch)], .6, h / 12)
    small = Part("small dial", 8.0, .9, .98, P_FOURTH)
    small.disc(BLUE, .0200, np.arange(.150, .075, -.0185), .064); small.disc_skin(.066, .170, .060, None, 60, 3); small.disc(GILT, .022, (.166,), .068)

    hub = lambda p, r, z, st: (p.disc(st, .021, np.arange(r - .01, .012, -.02), z), p.disc_skin(0, r, z - .003, None, 24, 1))
    tip = lambda y0, y1, w0, w1: (lambda y: lerp(w0, w1, (y - y0) / (y1 - y0)) * (1 if y < y1 - .06 else max(.25, (y1 - y) / .06)))
    hour = Part("hour hand", 8.5, .8, 1.16); hour.blade(HAND, .0205, -.13, .50, tip(-.13, .50, .036, .058), .095); hub(hour, .072, .098, HAND)
    minute = Part("minute hand", 8.9, .8, 1.28); minute.blade(HAND, .0205, -.17, .84, tip(-.17, .84, .030, .042), .125); hub(minute, .060, .128, HAND); minute.disc(RUBY, .024, (.014,), .134)
    second = Part("small second", 9.2, .6, 1.14, P_FOURTH); second.blade(RUBY, .020, -.05, .145, tip(-.05, .145, .011, .011), .085); hub(second, .026, .088, STEEL)
    bezel = Part("bezel", 9.4, 1.8, 1.66); bezel.torus(ROSE, .0265, .955, .072, .095, .85)

    for name, sg in (("strap top", 1), ("strap bottom", -1)):
        st = Part(name, 14.6, 1.7, 0.0)
        wide = lambda y: lerp(.350, .300, np.clip((y - 1.0) / 1.3, 0, 1))
        zc = lambda y: -.02 - .34 * np.maximum(0, y - 1.02) ** 2 + .05 * np.exp(-((y - 1.16) / .1) ** 2)
        for y in np.arange(1.035, 2.75, .0272):
            w = wide(y); t = np.array(list(run(2 * w, .0285))); x = t[:, 2] - w; o = 0 * x; d = (zc(y + .01) - zc(y)) / .01
            edge = np.abs(np.abs(x) - (w - .055)) < .016
            st.put(np.stack([x, o + sg * y, o + zc(y)], 1), np.stack([o + 1, o, o], 1), unit(np.stack([o, o + 1, o + sg * d], 1)), t[:, 0], t[:, 1], .0285, np.where(edge, STITCH, STRAP), (y - 1.03) / 1.75)
        y = np.linspace(1.0, 2.78, 24); w = wide(y); V = np.concatenate([np.stack([-w, sg * y, zc(y) - .004], 1), np.stack([w, sg * y, zc(y) - .004], 1)])
        i = np.arange(23); st.skin(V, np.concatenate([np.stack([i, i + 1, i + 24], 1), np.stack([i + 1, i + 25, i + 24], 1)]))
    return W


WHEELS = build()
PARTS = Part.all
NAME = {p.name: p for p in PARTS}
ORDER = np.argsort(np.argsort([p.lift for p in PARTS])) / (len(PARTS) - 1)      # closes from the bottom up
SPARE = 520                                  # letters no part needed; they stay in the air


# ------------------------------------------------------------ shaders

VS_SKIN = """#version 330 core
layout(location=0) in vec4 a; uniform sampler2D uPose; uniform mat4 uView, uProj; uniform mat3 uTurn; uniform vec3 uShift; uniform float uT; out float on;
void main(){ int i = int(a.w+.5); vec4 A = texelFetch(uPose,ivec2(0,i),0), B = texelFetch(uPose,ivec2(1,i),0), C = texelFetch(uPose,ivec2(2,i),0), D = texelFetch(uPose,ivec2(3,i),0);
  vec4 q = vec4(a.xyz,1); vec3 p = uTurn*(vec3(dot(A,q),dot(B,q),dot(C,q))+uShift);
  float order = mod(1.5707963-atan(a.y,a.x+1e-6), 6.2831853)/6.2831853;      // the skin follows the letters round, and never gets ahead of them
  on = uT-(D.x+D.y*(.80*order+.20)+1.0); gl_Position = uProj*(uView*vec4(p,1)); }"""
FS_SKIN = "#version 330 core\nin float on; void main(){ if (on < 0.) discard; }"

VS = """#version 330 core
layout(location=0) in vec4 a;       // part, place
layout(location=1) in vec4 b;       // reading direction, size
layout(location=2) in vec4 c;       // up, tile
layout(location=3) in vec4 d;       // width, order, material, lean
layout(location=4) in vec4 luck;
uniform sampler2D uPose, uShadow; uniform mat4 uView, uProj, uLamp; uniform mat3 uTurn; uniform vec3 uShift, uEye, uKey; uniform float uT, uClock, uWide, uTall;
uniform vec4 uStuff[11]; uniform float uShine[11];
out vec2 vUv; out vec3 vCol;
const float PI = 3.14159265;
vec2 onscreen(vec3 dir, vec3 v){ vec3 q = mat3(uView)*dir; return q.xy + q.z*v.xy/(-v.z); }
vec2 fit(vec2 v){ float l = length(v)+1e-5; return v*clamp(l,.55,1.04)/l; }
void main(){
  int i = int(a.x+.5); bool spare = a.x < -.5; float size = b.w;
  // Before they are needed, all letters turn together in one great ring, like the track of a clock.
  float w = luck.x*2.*PI - uClock*(.10+.10*luck.y), rr = 2.05+.62*(luck.y-.5)+.22*(luck.z-.5);
  vec3 ring = vec3(cos(w)*rr, sin(w)*rr*.94, (luck.w-.5)*.5+.35*sin(w*2.+.7));
  vec3 lit, p, al = vec3(1,0,0), up = vec3(0,1,0), n = vec3(0,0,1); float land = 0.;
  if (spare) {
    float s = smoothstep(11., 15., uT); vec2 seat = vec2(cos(w*.6+luck.w*6.)*uWide, 0.)*pow(luck.z,.55);
    seat.y = (luck.y*2.-1.)*uTall*1.05 + .05*sin(uClock*.3+luck.x*40.);
    p = mix(ring, vec3(seat.x+.06*sin(uClock*.23+luck.y*30.), seat.y, (luck.w-.55)*2.6), s);
    lit = mix(vec3(1.,.66,.34), vec3(.95,.90,.84), luck.z)*(.40+.35*sin(uClock*.8+luck.x*50.)); size = .020*mix(1., clamp(uTall/1.8,.4,2.2), s)*(.7+.7*luck.w);
  } else {
    vec4 A = texelFetch(uPose,ivec2(0,i),0), B = texelFetch(uPose,ivec2(1,i),0), C = texelFetch(uPose,ivec2(2,i),0), D = texelFetch(uPose,ivec2(3,i),0);
    vec4 q = vec4(a.yzw,1); mat3 R = transpose(mat3(A.xyz,B.xyz,C.xyz));
    vec3 home = uTurn*(vec3(dot(A,q),dot(B,q),dot(C,q))+uShift);
    al = normalize(uTurn*R*b.xyz); up = normalize(uTurn*R*c.xyz); n = normalize(cross(al,up));
    float late = D.x+D.y*(.80*d.y+.20*luck.w), t = clamp((uT-late)/1.15,0.,1.);
    land = t*t*t*(t*(t*6.-15.)+10.);
    p = mix(ring, home, land) + vec3(-sin(w),cos(w),0)*sin(PI*land)*-.45*(.4+luck.z) + vec3(0,0,.5)*sin(PI*land)*luck.y;

    // metal: a soft body colour, a tight shine, and a glint that differs from letter to letter
    vec4 S = uStuff[int(d.z+.5)]; float tight = uShine[int(d.z+.5)];
    vec3 V = normalize(uEye-p), N = n*(dot(n,V) < 0. ? -1. : 1.);
    vec3 J = normalize(N + (luck.xyz-.5)*.34), H = normalize(uKey+V), H2 = normalize(normalize(vec3(.75,-.15,.55))+V);
    vec3 s3 = (uLamp*vec4(p,1)).xyz*.5+.5; float sh = 0.;
    for (int k = 0; k < 12; k++) { float g = float(k)*2.4, r = sqrt((float(k)+.5)/12.)*.010;
      sh += textureLod(uShadow, s3.xy+vec2(cos(g),sin(g))*r, 0.).r > s3.z-.006 ? 1. : 0.; } sh /= 12.;
    float body = .17+(.10+.90*sh)*.62*smoothstep(-.15,1.,dot(N,uKey)) + .14*max(dot(N,normalize(vec3(.75,-.15,.55))),0.);
    float shine = pow(max(dot(J,H),0.),tight)*(.12+.88*sh) + .30*pow(max(dot(J,H2),0.),tight*.7);
    float rim = pow(1.-abs(dot(N,V)),3.)*.20;
    lit = S.rgb*(body*1.05+rim) + mix(S.rgb,vec3(1.,.95,.86),.45)*shine*S.w*.95;
    lit *= .86+.28*luck.y;
    vec3 idle = mix(S.rgb,vec3(1.,.72,.42),.35)*(.16+.20*luck.z);
    lit = mix(idle, lit, smoothstep(.55,1.,land)) + S.rgb*.35*sin(PI*land)*step(.6,luck.x);
    size *= mix(.62, 1., smoothstep(0.,.8,land));
  }
  lit *= smoothstep(0.,1.4,uT+.6*luck.x-.3);
  vec3 v = (uView*vec4(p,1)).xyz;
  float f = smoothstep(.70,1.,land);
  vec2 x = fit(onscreen(al,v)), y = fit(onscreen(up,v)); float cr = x.x*y.y-x.y*y.x; x *= cr > 0. ? 1. : -1.;
  y = mix(vec2(-x.y,x.x)*.7, y, clamp((abs(cr)-.15)/.25,0.,1.));
  x = mix(vec2(1,0), x, f); y = mix(vec2(0,1), y, f);
  float lean = d.w + (1.-land)*((luck.x-.5)*8.+uClock*(luck.y-.5)*1.2), flip = (1.-land)*((luck.z-.5)*8.+uClock*(luck.w-.5)*1.6);
  float cs = cos(lean), sn = sin(lean), face = cos(flip); if (abs(face) < .2) face = .2;
  vec2 x2 = (x*cs+y*sn)*face, y2 = y*cs-x*sn;
  vec2 q2 = vec2(gl_VertexID&1, gl_VertexID>>1), e = vec2((q2.x*2.-1.)*min(d.x*.5+.12,1.7), mix(-.74,.70,q2.y));
  v += normalize(-v)*.012 + vec3(x2*e.x+y2*e.y,0)*size;
  int tile = int(c.w+.5); vUv = (vec2(float(tile%9)*224.,float(tile/9)*96.)+vec2(112.+64.*e.x,46.-64.*e.y))/2048.;
  vCol = lit*1.35;
  gl_Position = max(lit.r,max(lit.g,lit.b)) < .008 ? vec4(2,2,2,1) : uProj*vec4(v,1);
}"""
FS = """#version 330 core
uniform sampler2D uTiles; in vec2 vUv; in vec3 vCol; out vec4 o;
void main(){ vec2 d = fwidth(vUv)*2048.; float lod = max(0., log2(max(d.x,d.y)));
  float c = min(1., texture(uTiles,vUv).r*(1.15+lod*.24)); if (c < .02) discard; o = vec4(vCol, c); }"""
VS_FULL = "#version 330 core\nout vec2 uv; void main(){ uv = vec2(gl_VertexID&1,gl_VertexID>>1)*2.; gl_Position = vec4(uv*2.-1.,0,1); }"
FS_BLUR = """#version 330 core
uniform sampler2D uA; uniform vec2 uD; in vec2 uv; out vec4 o;
void main(){ vec3 c = vec3(0); float s = 0.; for (int i = -6; i <= 6; i++) { float w = exp(-float(i*i)/12.); c += texture(uA,uv+uD*float(i)).rgb*w; s += w; } o = vec4(c/s,1); }"""
FS_OUT = """#version 330 core
uniform sampler2D uA, uB, uC; in vec2 uv; out vec4 o;
void main(){ vec3 c = texture(uA,uv).rgb + texture(uB,uv).rgb*.24 + texture(uC,uv).rgb*.22;
  c = mix(c, 1.-.3*exp(-(c-.7)/.3), step(.7,c)); o = vec4(c,1); }"""
SAMPLERS = {"uPose", "uTiles", "uShadow", "uA", "uB", "uC"}


class Program:
    def __init__(self, vs, fs):
        self.id = shaders.compileProgram(shaders.compileShader(vs, GL_VERTEX_SHADER), shaders.compileShader(fs, GL_FRAGMENT_SHADER), validate=False)
        self.where = {}

    def use(self, **values):
        glUseProgram(self.id)
        for k, v in values.items():
            if k not in self.where: self.where[k] = glGetUniformLocation(self.id, k)
            at, s = self.where[k], np.shape(v)
            if at < 0: continue
            if k in SAMPLERS: glUniform1i(at, v)
            elif k == "uStuff": glUniform4fv(at, len(v), v)
            elif k == "uShine": glUniform1fv(at, len(v), v)
            elif s == (): glUniform1f(at, float(v))
            elif s == (4, 4): glUniformMatrix4fv(at, 1, GL_TRUE, np.asarray(v, np.float32))
            elif s == (3, 3): glUniformMatrix3fv(at, 1, GL_TRUE, np.asarray(v, np.float32))
            elif s == (2,): glUniform2f(at, *map(float, v))
            else: glUniform3f(at, *map(float, v))


def look(eye, at):
    z = unit(eye - at); x = unit(np.array([z[2], 0, -z[0]])); m = np.eye(4)
    m[:3, :3] = [x, np.cross(z, x), z]; m[:3, 3] = -m[:3, :3] @ eye
    return m


def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


KEY = unit(np.array([-.50, .62, .72]))
LAMP = np.diag([1 / 2.6, 1 / 2.6, -1 / 6, 1.]) @ look(KEY * 6, np.zeros(3)); LAMP[2, 3] -= 1
FOV = np.tan(np.radians(17.5))
#                  time, tilt, turn, distance, which height to look at
SHOTS = np.array([[0, .80, -.75, 6.6, -.55], [1.5, .76, -.62, 3.5, -.66], [3.2, .78, -.36, 3.7, -.36], [5.0, .88, -.05, 5.4, -.28], [7.6, .98, .30, 8.2, .0],
                  [10.6, .95, .62, 9.0, .22], [12.2, .90, .74, 8.0, .14], [14.4, .42, .42, 5.2, .0], [16.6, .10, .0, 4.9, .0], [18.5, .06, -.12, 5.0, .0]])
END = SHOTS[-1, 0]
_G = np.gradient(SHOTS[:, 1:], SHOTS[:, 0], axis=0); _G[0] = _G[-1] = 0


def shot(t):
    T, P = SHOTS[:, 0], SHOTS[:, 1:]
    i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)); s = T[i + 1] - T[i]; k = np.clip((t - T[i]) / s, 0, 1)
    return (2*k**3-3*k*k+1)*P[i] + (k**3-2*k*k+k)*s*_G[i] + (3*k*k-2*k**3)*P[i+1] + (k**3-k*k)*s*_G[i+1]


# ------------------------------------------------------------ the window

class Watch:
    def __init__(self, size=None):
        if not glfw.init(): sys.exit("Could not open a window: no display found.")
        for k, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True)): glfw.window_hint(k, v)
        mode = glfw.get_video_mode(glfw.get_primary_monitor()).size
        h = int(mode.height * .86); size = size or (min(int(h * 1.1), mode.width), h)
        self.win = glfw.create_window(*size, "Watch", None, None)
        if not self.win: sys.exit("Your graphics driver does not offer OpenGL 3.3. Updating the graphics driver usually fixes this.")
        glfw.set_window_pos(self.win, max(0, (mode.width - size[0]) // 2), max(30, (mode.height - size[1]) // 2))
        glfw.make_context_current(self.win); glfw.swap_interval(1)
        self.windowed, self.clock = None, 0.0
        self.setup(); self.restart()
        for name in ("cursor_pos", "mouse_button", "scroll", "key"): getattr(glfw, f"set_{name}_callback")(self.win, getattr(self, "on_" + name))

    def restart(self):
        self.t, self.down = 0.0, None
        self.apart, self.want_apart = 1.0, None          # None: the script decides
        self.yaw = self.pitch = 0.0; self.zoom = 1.0; self.want = [0.0, 0.0, 1.0]

    def setup(self):
        rows = np.concatenate([r for p in PARTS for r in p.rows])
        n = SPARE; g = [GLYPHS[i] for i in rng.integers(len(GLYPHS), size=n)]
        spare = np.zeros((n, rows.shape[1])); spare[:, 0] = -1; spare[:, 4] = 1; spare[:, 9] = 1; spare[:, 11] = [t for t, _ in g]; spare[:, 12] = [a for _, a in g]; spare[:, 16:] = rng.random((n, 4))
        data = np.concatenate([rows, spare]).astype(np.float32); self.count = len(data)
        self.vao = glGenVertexArrays(1); glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, glGenBuffers(1)); glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        for i in range(5):
            glEnableVertexAttribArray(i); glVertexAttribPointer(i, 4, GL_FLOAT, False, 80, ctypes.c_void_p(16 * i)); glVertexAttribDivisor(i, 1)
        V, T, k = [], [], 0
        for p in PARTS:
            for v, tri in zip(p.V, p.T):
                V.append(np.column_stack([v, np.full(len(v), p.id)]))
            for tri in p.T: T.append(tri + k)
            k += sum(map(len, p.V))
        V, T = np.concatenate(V).astype(np.float32), np.concatenate(T).astype(np.uint32); self.tris = T.size
        self.skin = glGenVertexArrays(1); glBindVertexArray(self.skin)
        glBindBuffer(GL_ARRAY_BUFFER, glGenBuffers(1)); glBufferData(GL_ARRAY_BUFFER, V.nbytes, V, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 4, GL_FLOAT, False, 16, None)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, glGenBuffers(1)); glBufferData(GL_ELEMENT_ARRAY_BUFFER, T.nbytes, T, GL_STATIC_DRAW)
        self.bare = glGenVertexArrays(1); glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        self.tiles = self.tex(2048, 2048, GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR, SHEET)
        glGenerateMipmap(GL_TEXTURE_2D); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, -.5)
        self.pose = self.tex(4, len(PARTS), GL_RGBA32F, GL_RGBA, GL_FLOAT, GL_NEAREST, np.zeros((len(PARTS), 4, 4), np.float32))
        self.shadow = self.tex(1536, 1536, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST, None)
        self.shadow_fb = glGenFramebuffers(1); glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fb)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.shadow, 0); glDrawBuffer(GL_NONE); glReadBuffer(GL_NONE)
        self.P, self.Pskin, self.Pblur, self.Pout = Program(VS, FS), Program(VS_SKIN, FS_SKIN), Program(VS_FULL, FS_BLUR), Program(VS_FULL, FS_OUT)
        self.P.use(uStuff=np.array([[*c, m] for c, m, _ in STUFF], np.float32), uShine=np.array([s for *_, s in STUFF], np.float32))
        self.size, self.targets = None, []

    def tex(self, w, h, inner, fmt, kind, filt, data):
        t = glGenTextures(1); glActiveTexture(GL_TEXTURE7); glBindTexture(GL_TEXTURE_2D, t)
        glTexImage2D(GL_TEXTURE_2D, 0, inner, w, h, 0, fmt, kind, data)
        for k, v in ((GL_TEXTURE_MIN_FILTER, filt), (GL_TEXTURE_MAG_FILTER, filt), (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)): glTexParameteri(GL_TEXTURE_2D, k, v)
        return t

    def resize(self, w, h):
        for f, t, r, *_ in self.targets:
            glDeleteFramebuffers(1, [f]); glDeleteTextures(1, [t])
            if r: glDeleteRenderbuffers(1, [r])
        self.targets = []
        for k in (1, 4, 4, 12, 12):
            a, b = max(1, w // k), max(1, h // k)
            f, t, r = glGenFramebuffers(1), self.tex(a, b, GL_RGBA16F, GL_RGBA, GL_FLOAT, GL_LINEAR, None), None
            glBindFramebuffer(GL_FRAMEBUFFER, f); glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0)
            if k == 1:
                r = glGenRenderbuffers(1); glBindRenderbuffer(GL_RENDERBUFFER, r); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, a, b)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, r)
            self.targets.append((f, t, r, a, b))
        self.size = (w, h)

    def bind(self, unit_, t): glActiveTexture(GL_TEXTURE0 + unit_); glBindTexture(GL_TEXTURE_2D, t)

    # --- how it runs

    def now(self):
        n = time.time(); L = time.localtime(n); return L.tm_hour % 12, L.tm_min, L.tm_sec + n % 1

    def angles(self):
        """Every wheel's angle follows from the one before it: tooth against gap, in the ratio of their teeth."""
        h, m, s = self.now()
        beat = np.floor(s * 5) / 5 + .2 * smooth(0, .35, (s * 5) % 1)                       # five ticks a second
        spin = -TAU * beat / 60 - TAU * m - self.windup                                       # the fourth wheel carries the seconds
        W, A = WHEELS, {}
        train = [("barrel", "centre"), ("centre", "third"), ("third", "fourth"), ("fourth", "escape")]
        A["fourth"] = spin
        def follow(big, small, know):
            a, b = W[big], W[small]; d = b.at - a.at; al = np.arctan2(d[1], d[0]); N, n = a.N, b.pinion
            if know == "small":                                                               # work back up the train
                v = n * (al + np.pi - A[small]) / TAU; A[big] = al - TAU * (.5 - v) / N
            else:
                u = N * (al - A[big]) / TAU; A[small] = al + np.pi - TAU * (.5 - u) / n
        follow("third", "fourth", "small"); follow("centre", "third", "small"); follow("barrel", "centre", "small"); follow("fourth", "escape", "big")
        return A, h, m, s, beat

    def poses(self):
        A, h, m, s, beat = self.angles()
        set_ = smooth(10.2, 13.6, self.t)                                                     # hands sweep from twelve to now
        minutes = (h * 60 + m + s / 60) * set_
        turn = {k: A[k] for k in WHEELS}
        swing = np.sin(TAU * 1.25 * self.clock)
        turn.update({"balance": 2.0 * swing, "spring": .35 * swing, "hour hand": -TAU * minutes / 720, "minute hand": -TAU * minutes / 60, "small second": -TAU * beat / 60 * set_})
        out = np.zeros((len(PARTS), 4, 4), np.float32)
        for p, o in zip(PARTS, ORDER):
            x = smooth(0, 1, self.apart * 1.6 - .6 * (1 - o))
            R = rz(turn.get(p.name, 0.0))
            if p.name == "spring": R = R * np.array([1 + .07 * swing, 1 + .07 * swing, 1])
            at = p.at + [0, 0, p.lift * x]
            if p.name == "crown": at = at + [.42 * x, 0, 0]
            if p.name.startswith("strap"): at = at + [0, (.55 if "top" in p.name else -.55) * x, -.95 * x]
            out[p.id, :3, :3], out[p.id, :3, 3], out[p.id, 3, :2] = R, at, (p.start, p.length)
        return out

    def update(self, dt):
        self.clock += dt; self.t += dt
        if self.want_apart is None: self.apart = 1 - smooth(11.6, 14.6, self.t)
        else:
            step = dt / 2.6; self.apart = float(np.clip(self.apart + np.clip(self.want_apart - self.apart, -step, step), 0, 1))
        # the wheels run fast while you watch them being built, then settle to real time
        rate = 1.5 * (1 - smooth(12, 16, self.t)) + (.9 * smooth(0, 1, self.apart) if self.want_apart is not None else 0)
        self.windup = getattr(self, "windup", 0.0) + dt * rate
        k = 1 - np.exp(-9 * dt)
        self.yaw += (self.want[0] - self.yaw) * k; self.pitch += (self.want[1] - self.pitch) * k; self.zoom += (self.want[2] - self.zoom) * k

    def draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        if w < 2 or h < 2: return
        if self.size != (w, h): self.resize(w, h)
        tilt, turn, dist, high = shot(self.t)
        if self.want_apart is not None:
            a = smooth(0, 1, self.apart); tilt, turn, dist, high = tilt + .98 * a, turn + .45 * a, dist + 4.0 * a, high + .22 * a
        idle = smooth(END - 2, END + 3, self.t); turn += idle * .22 * np.sin(self.clock * .35); tilt += idle * .06 * np.sin(self.clock * .27)
        dist *= self.zoom * max(1, .80 * h / w)
        R = rx(-tilt + self.pitch) @ ry(0) @ rz(0); R = ry(self.yaw) @ R @ rz(turn * smooth(0, .5, tilt)) @ ry(turn * (1 - smooth(0, .5, tilt)))
        shift, eye = np.array([0, 0, -high]), np.array([0, 0, dist]); view = np.eye(4); view[2, 3] = -dist
        n, f = .05, 40.; proj = np.array([[h / w / FOV, 0, 0, 0], [0, 1 / FOV, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)], [0, 0, -1, 0]])
        self.bind(0, self.pose); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, len(PARTS), GL_RGBA, GL_FLOAT, self.poses())
        self.bind(2, self.tiles); self.bind(3, 0)
        both = dict(uPose=0, uTurn=R, uShift=shift, uT=self.t)
        glEnable(GL_DEPTH_TEST); glDepthMask(True); glDisable(GL_BLEND)
        glBindVertexArray(self.skin)
        glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fb); glViewport(0, 0, 1536, 1536); glClear(GL_DEPTH_BUFFER_BIT)
        self.Pskin.use(**both, uView=np.eye(4), uProj=LAMP); glDrawElements(GL_TRIANGLES, self.tris, GL_UNSIGNED_INT, None)
        glBindFramebuffer(GL_FRAMEBUFFER, self.targets[0][0]); glViewport(0, 0, w, h); glClearColor(0, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glColorMask(False, False, False, False); self.Pskin.use(uView=view, uProj=proj); glDrawElements(GL_TRIANGLES, self.tris, GL_UNSIGNED_INT, None); glColorMask(True, True, True, True)
        self.bind(3, self.shadow); glDepthMask(False); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindVertexArray(self.vao)
        self.P.use(**both, uTiles=2, uShadow=3, uLamp=LAMP, uView=view, uProj=proj, uEye=eye, uKey=KEY, uClock=self.clock, uWide=dist * FOV * w / h * 1.15, uTall=dist * FOV)
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, self.count)
        glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); glBindVertexArray(self.bare)
        def full(to, prog, src, **u):
            fb, _, _, a, b = to or (0, 0, 0, w, h)
            glBindFramebuffer(GL_FRAMEBUFFER, fb); glViewport(0, 0, a, b)
            for i, s in enumerate(src): self.bind(4 + i, s)
            prog.use(uA=4, **u); glDrawArrays(GL_TRIANGLES, 0, 3)
        T = self.targets
        for src, x, y in ((T[0], T[1], T[2]), (T[2], T[3], T[4])):
            full(x, self.Pblur, [src[1]], uD=(1 / x[3], 0)); full(y, self.Pblur, [x[1]], uD=(0, 1 / x[4]))
        full(None, self.Pout, [T[0][1], T[2][1], T[4][1]], uB=5, uC=6)

    # --- mouse and keys

    def on_mouse_button(self, win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT: self.down = glfw.get_cursor_pos(win) if action == glfw.PRESS else None

    def on_cursor_pos(self, win, x, y):
        if not self.down: return
        dx, dy = x - self.down[0], y - self.down[1]; self.down = (x, y)
        self.want[0] += dx * .007; self.want[1] = float(np.clip(self.want[1] + dy * .006, -1.5, 1.9))

    def on_scroll(self, win, dx, dy): self.want[2] = float(np.clip(self.want[2] * np.exp(-dy * .12), .22, 1.8))

    def on_key(self, win, key, code, action, mods):
        if action != glfw.PRESS: return
        if key == glfw.KEY_ESCAPE: glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R: self.restart()
        elif key == glfw.KEY_SPACE and self.t > 16.5: self.want_apart = 0.0 if (self.want_apart or 0) > .5 else 1.0
        elif key in (glfw.KEY_F, glfw.KEY_F11):
            if self.windowed: glfw.set_window_monitor(win, None, *self.windowed, 0); self.windowed = None
            else:
                self.windowed = (*glfw.get_window_pos(win), *glfw.get_window_size(win)); m = glfw.get_primary_monitor(); v = glfw.get_video_mode(m)
                glfw.set_window_monitor(win, m, 0, 0, v.size.width, v.size.height, v.refresh_rate)
            glfw.swap_interval(1)

    def run(self):
        last = time.perf_counter()
        while not glfw.window_should_close(self.win):
            now = time.perf_counter(); self.update(min(now - last, .05)); last = now
            self.draw(); glfw.swap_buffers(self.win); glfw.poll_events()
        glfw.terminate()


def complain(text):
    if sys.platform == "win32": ctypes.windll.user32.MessageBoxW(0, text, "Watch", 0x10)
    sys.exit(text)


if __name__ == "__main__":
    print(__doc__)
    try: Watch().run()
    except SystemExit as e:
        if e.code: complain(str(e.code))
    except Exception:
        import traceback; complain(traceback.format_exc()[-1500:])
