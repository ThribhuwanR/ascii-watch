"""A hand-wound mechanical watch, every part of it made of letters: the word "time" in 26 languages. It runs, and tells your time.

    Move      W A S D   fly closer, left, back, right      Q E   down, up      Shift  faster
              drag      turn it, about whatever you are looking at             scroll  zoom      right-drag  slide
              H         home: back to the first view       B     look at the back / the front
    Watch     Space     take it apart / put it back (during the build: skip to the end)
              left, right   run it slower, faster          T     slow motion: watch, and hear, the escapement
              up, down      volume                         M     mute
              C         wind it by the crown               X     see through everything
              R         from the start                     F     full screen
              Tab       hide the list of controls          Esc   quit

The design lives in movement.py. This file only runs it.
"""
import ctypes, json, sys, time
from pathlib import Path
import numpy as np
from sound import Sound
import glfw
import OpenGL
OpenGL.ERROR_CHECKING = "--check" in sys.argv
from OpenGL.GL import *
from OpenGL.GL import shaders

HERE = Path(__file__).parent
_npz, _m = np.load(HERE / "letters.npz"), np.load(HERE / "movement.npz")
SHEET, PHRASES = _npz["sheet"], json.loads(str(_npz["phrases"]))
GLYPHS = [(t, a) for p in PHRASES for t, a in p if t >= 0]
PARTS, GEAR = json.loads(str(_m["meta"])), json.loads(str(_m["gear"]))
# It opens with what gives it life: these come first, together, and are wound. Everything else waits for them.
FIRST = {"barrel": .1, "mainspring": .3, "barrel arbor": .5, "crown wheel": .5, "winding pinion": .6, "stem": .7, "crown": .8, "ratchet wheel": .9, "click": 1.0,
         "sliding pinion": .8, "click spring": 1.1, "crown wheel core": 1.1, "ratchet screw": 1.2, "crown wheel screw": 1.2, "click screw": 1.2, "click spring screw": 1.2}
WIND, STROKES, TEETH = 2.7, 6, 9             # when the winding starts, how many turns of the fingers, teeth to each
INTRO = 6.6                                  # and how much later the rest begins
for p in PARTS:
    if p["name"] in FIRST: p["start"], p["length"] = FIRST[p["name"]], .7
    else: p["start"] += INTRO
rng = np.random.default_rng(1010)
TAU = 2 * np.pi


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


# ------------------------------------------------------------ materials: two tones and what lies between them, burnt gold and warm ivory
#  colour, how metallic, how tight the shine                                 in the order movement.py names them
STUFF = [((1.00, .64, .29), .62, 14),      # gold: wheels, case
         ((.92, .54, .26), .58, 12),       # bridges, a little deeper
         ((.74, .63, .47), .40, 12),       # ivory: dial, polished edges of the bridges
         ((.50, .27, .10), .30, 8),        # plate and undersides: the background
         ((1.00, .74, .36), .70, 16),      # light gold: markers, small polished pieces
         ((.80, .71, .57), .55, 14),       # steel, warm
         ((1.05, .92, .70), .70, 14),      # springs and screws
         ((1.00, .40, .15), .80, 16),      # jewels: a warm ember
         ((.30, .20, .11), .15, 8),        # print
         ((1.22, 1.12, .94), .66, 14),     # hands
         ((.34, .285, .225), .22, 7),      # strap
         ((.72, .56, .35), .35, 10),       # thread
         ((.42, .38, .32), .50, 14)]       # glass
NAME = {p["name"]: i for i, p in enumerate(PARTS)}
_far = np.array([abs(p["lift"]) for p in PARTS]); ORDER = np.argsort(np.argsort(_far)) / (len(PARTS) - 1)
SPEEDS = [.055, .25, 1, 8, 60, 400]          # what the left and right arrows step through; 1 is real time
SPARE = 1100                                 # letters no part needed; they stay in the air
GAP = .27                                    # how far apart the pieces float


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
uniform sampler2D uPose, uShadow; uniform mat4 uView, uProj, uLamp; uniform mat3 uTurn; uniform vec3 uShift, uEye, uKey; uniform float uT, uClock, uReach, uSoft, uThrough; uniform float uSpring, uPower; uniform vec4 uCoil; uniform vec3 uDrift; uniform mat3 uRoom;
uniform vec4 uStuff[13]; uniform float uShine[13];
out vec2 vUv; out vec3 vCol;
const float PI = 3.14159265;
mat3 spin(vec3 e){ vec3 c = cos(e), s = sin(e);              // turned about all three axes
  return mat3(1,0,0, 0,c.x,s.x, 0,-s.x,c.x)*mat3(c.y,0,-s.y, 0,1,0, s.y,0,c.y)*mat3(c.z,s.z,0, -s.z,c.z,0, 0,0,1); }
float box(float x, float a, float b, float s){ return smoothstep(a-s,a+s,x)*(1.-smoothstep(b-s,b+s,x)); }
float studio(vec3 r){                                        // what polished metal sees: a big soft light above, a strip on each side, a dark room
  return 1.25*box(r.y,.30,.80,.16)*box(r.x,-.75,.55,.25)*step(0.,r.z+.6) + .75*box(r.x,.62,.86,.07)*box(r.y,-.6,.6,.2) + .45*box(r.x,-.92,-.74,.06) + .20*smoothstep(-.2,1.,r.z) + .05; }
vec2 onscreen(vec3 q, vec3 v){ return q.xy + q.z*v.xy/(-v.z); }
void main(){
  int i = int(a.x+.5); bool spare = a.x < -.5; float size = b.w;
  // Before they are needed, all letters turn together in one great ring, like the track of a clock.
  float w = luck.x*2.*PI - uClock*(.10+.10*luck.y), rr = 2.05+.62*(luck.y-.5)+.22*(luck.z-.5);
  vec3 ring = vec3(cos(w)*rr, sin(w)*rr*.94, (luck.w-.5)*.5+.35*sin(w*2.+.7));
  vec3 tumble = (luck.xyz-.5)*2.*PI + uClock*(luck.yzw-.5)*1.5;
  vec3 lit, p, al = vec3(1,0,0), up = vec3(0,1,0), n; float land = 0.;
  if (spare) {
    // Loose letters fill the room without end: each belongs to a grid that repeats for ever, fine near you, coarser further out.
    float s = smoothstep(15., 26., uT), L = 1.3*exp2(floor(luck.w*4.));
    vec3 q = mod((luck.xyz*2.-1.)*L + L*.02*sin(uClock*vec3(.13,.17,.15)+luck.yzx*40.) - uDrift + L, 2.*L) - L;
    p = mix(ring, uRoom*q, s); mat3 G = spin(tumble); al = G*al; up = G*up;
    vec3 k = abs(q)/L; float edge = 1.-smoothstep(.78,1.,max(k.x,max(k.y,k.z)));
    lit = mix(vec3(1.,.60,.26), vec3(.90,.78,.58), luck.y)*(.34+.22*sin(uClock*.5+luck.x*50.));
    lit *= mix(1., edge*smoothstep(.40,.75,L/uReach)*smoothstep(.10,.30,length(p-uEye)/L), s);
    size = mix(.021, .0052*L*(.8+.7*luck.z), s);
  } else {
    vec4 A = texelFetch(uPose,ivec2(0,i),0), B = texelFetch(uPose,ivec2(1,i),0), C = texelFetch(uPose,ivec2(2,i),0), D = texelFetch(uPose,ivec2(3,i),0);
    vec3 at = a.yzw, along = b.xyz, over = c.xyz;
    if (abs(a.x-uSpring) < .5) {                                              // the mainspring: slack it lies against the wall of the barrel, wound it hugs the arbor
      float r0 = uCoil.x*uCoil.x, area = uCoil.z*uCoil.z-r0, hole = mix(uCoil.w*uCoil.w-area, r0, uPower), s = d.y;
      float r = sqrt(hole+s*area); r = mix(uCoil.x, r, smoothstep(0.,.07,s)); float th = -2.*PI*(uCoil.w-sqrt(hole+s*area))/uCoil.y;
      vec2 e = vec2(cos(th),sin(th)); at.xy = e*r; along = vec3(-e.y,e.x,0); over = vec3(-e*cos(1.05), sin(1.05));
    }
    vec4 q = vec4(at,1); mat3 R = transpose(mat3(A.xyz,B.xyz,C.xyz));
    vec3 home = uTurn*(vec3(dot(A,q),dot(B,q),dot(C,q))+uShift);
    al = normalize(uTurn*R*along); up = normalize(uTurn*R*over); n = normalize(cross(al,up));
    float late = D.x+D.y*(.80*d.y+.20*luck.w), t = clamp((uT-late)/1.15,0.,1.);
    land = t*t*t*(t*(t*6.-15.)+10.);
    p = mix(ring, home, land) + vec3(-sin(w),cos(w),0)*sin(PI*land)*-.45*(.4+luck.z) + vec3(0,0,.5)*sin(PI*land)*luck.y;

    // In the air a letter tumbles freely; as it lands it turns into its place, and keeps a slight tilt of its own.
    vec3 V = normalize(uEye-p); float away = 1.-smoothstep(.45,1.,land);
    float inside = dot(n,V) < 0. ? 1. : 0.;
    if (inside > .5 && land > .5) { al = -al; n = -n; }                              // from behind it still reads
    mat3 F = mat3(al,up,n)*spin(mix((luck.yzx-.5)*vec3(.20,.24,0.)+vec3(0,0,d.w), tumble*1.6, away));
    al = F[0]; up = F[1]; n = F[2];

    // metal
    vec4 S = uStuff[int(d.z+.5)]; float tight = uShine[int(d.z+.5)];
    vec3 N = n*(dot(n,V) < 0. ? -1. : 1.), H = normalize(uKey+V);
    vec3 s3 = (uLamp*vec4(p,1)).xyz*.5+.5; float sh = 0.;
    for (int k = 0; k < 8; k++) { float g = float(k)*2.4, r = sqrt((float(k)+.5)/8.)*.008;
      sh += textureLod(uShadow, s3.xy+vec2(cos(g),sin(g))*r, 0.).r > s3.z-.005 ? 1. : 0.; } sh = mix(mix(.30,1.,sh/8.), 1., uSoft);
    float nl = dot(N,uKey), body = .17+(.14+.86*sh)*.56*smoothstep(-.35,1.,nl);
    float env = studio(reflect(-V,N))*(.30+.70*sh), shine = pow(max(dot(N,H),0.),tight)*(.10+.90*sh);
    lit = S.rgb*(body+.62*env*S.w) + mix(S.rgb,vec3(1.,.88,.68),.50)*(shine*.50+.10*env*env)*S.w;
    lit *= (.90+.20*luck.y)*mix(1., .45, inside*step(.1,fract(d.z)))*mix(1., .5, uThrough);
    vec3 idle = mix(S.rgb,vec3(1.,.66,.30),.55)*(.15+.20*luck.z);
    lit = mix(idle, lit, smoothstep(.55,1.,land)) + S.rgb*.35*sin(PI*land)*step(.6,luck.x);
    size *= mix(.66, 1., smoothstep(0.,.8,land));
  }
  lit *= smoothstep(0.,1.4,uT+.6*luck.x-.3);
  lit *= smoothstep(size*2.2, size*7., length(p-uEye));                             // letters you fly through melt away
  vec3 v = (uView*vec4(p,1)).xyz; mat3 W = mat3(uView);
  vec2 x = onscreen(W*al,v), y = onscreen(W*up,v); float lx = length(x)+1e-5, ly = length(y)+1e-5;
  x *= max(lx,.20)/lx; y *= max(ly,.20)/ly;                                          // edge-on, but never quite gone
  vec2 q2 = vec2(gl_VertexID&1, gl_VertexID>>1), e = vec2((q2.x*2.-1.)*min(d.x*.5+.12,1.7), mix(-.74,.70,q2.y));
  v += normalize(-v)*.005 + vec3(x*e.x+y*e.y,0)*size;
  int tile = int(c.w+.5); vUv = (vec2(float(tile%9)*224.,float(tile/9)*96.)+vec2(112.+64.*e.x,46.-64.*e.y))/2048.;
  vCol = lit*1.18;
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
void main(){ vec3 c = texture(uA,uv).rgb + texture(uB,uv).rgb*.20 + texture(uC,uv).rgb*.24;
  c = mix(c, 1.-.3*exp(-(c-.7)/.3), step(.7,c)); o = vec4(c,1); }"""
VS_PANEL = """#version 330 core
uniform vec4 uBox; out vec2 uv; void main(){ uv = vec2(gl_VertexID&1,gl_VertexID>>1); gl_Position = vec4(mix(uBox.xy,uBox.zw,uv),0,1); }"""
FS_PANEL = """#version 330 core
uniform sampler2D uA; uniform float uTop[24], uLit[24]; uniform float uRow, uShow, uSpeedRow, uVolRow, uVol, uSpeed; in vec2 uv; out vec4 o;
void main(){ float a = texture(uA, vec2(uv.x,1.-uv.y)).r, y = 1.-uv.y, lit = 0.; for (int i = 0; i < 24; i++) if (y >= uTop[i] && y < uTop[i]+uRow) lit = uLit[i];
  float x = (uv.x-.70)/.24, on = 0.; vec2 px = vec2(fwidth(uv.x)/.24, fwidth(y));
  if (x > -.02 && x < 1.02) {
    float v = abs(y-uVolRow)/px.y, s = abs(y-uSpeedRow)/px.y;
    if (v < 1.6) on = x <= uVol && x >= 0. ? 1. : .28;                                   // how loud
    float k = clamp(floor(x*5.+.5),0.,5.), d = length(vec2((x-k/5.)/px.x, s));           // which speed: the third dot is real time
    if (s < 6.) on = max(on, abs(k-uSpeed) < .5 ? 1.-smoothstep(2.8,3.8,d) : .45*(1.-smoothstep(1.4,2.2,d)));
  }
  o = vec4(mix(vec3(.86,.78,.64), vec3(1.,.72,.34), max(lit,step(.5,on))), max(a*mix(.86,1.,lit),on)*uShow); }"""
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
            elif s == (4,): glUniform4f(at, *map(float, v))
            elif s == (24,): glUniform1fv(at, 24, np.asarray(v, np.float32))
            else: glUniform3f(at, *map(float, v))


def look(eye, at):
    z = unit(eye - at); x = unit(np.array([z[2], 0, -z[0]])); m = np.eye(4)
    m[:3, :3] = [x, np.cross(z, x), z]; m[:3, 3] = -m[:3, :3] @ eye
    return m


def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


KEY = unit(np.array([-.50, .62, .72]))
LAMP = np.diag([1 / 2.7, 1 / 2.7, -1 / 7, 1.]) @ look(KEY * 7, np.zeros(3)); LAMP[2, 3] -= 1
FOV = np.tan(np.radians(17.5))
#                  time, tilt, turn, distance, which height to look at, turned over (pi: the bridges face you)
SHOTS = np.array([[0, .74, -.70, 5.8, -.95, np.pi], [1.8, .70, -.55, 3.3, -.98, np.pi], [4.0, .76, -.25, 3.9, -.70, np.pi], [6.5, .88, .15, 5.8, -.85, np.pi], [9.5, .92, .50, 7.4, -1.05, np.pi],
                  [12.0, .84, .80, 6.0, -.65, np.pi], [13.9, .42, .95, 3.6, -.12, np.pi], [15.4, .26, 1.08, 3.3, -.12, np.pi - .15], [17.4, .74, .95, 5.2, .10, 0], [19.3, .98, .70, 7.6, -.20, 0],
                  [21.2, .92, .48, 7.4, -.20, 0], [23.0, .46, .20, 4.5, .0, 0], [24.6, .20, .05, 4.3, .0, 0], [27.4, .10, .0, 4.9, .0, 0], [29.4, .06, -.10, 5.0, .0, 0]])
END = SHOTS[-1, 0]
_G = np.gradient(SHOTS[:, 1:], SHOTS[:, 0], axis=0); _G[0] = _G[-1] = 0


SHOTS[:, 0] += INTRO; SHOTS[0, 0] = INTRO + 1.6
SHOTS = np.vstack([[[0, .62, -.75, 4.6, -.10, np.pi], [2.6, .56, -.50, 2.9, -.08, np.pi], [5.2, .42, -.20, 2.5, -.08, np.pi], [7.3, .56, -.10, 2.9, -.10, np.pi]], np.delete(SHOTS, 1, 0)])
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
        self.windowed, self.clock, self.sound, self.help = None, 0.0, Sound(), True
        self.loudness()
        self.setup(); self.restart()
        for name in ("cursor_pos", "mouse_button", "scroll", "key"): getattr(glfw, f"set_{name}_callback")(self.win, getattr(self, "on_" + name))

    def restart(self):
        self.t, self.down = 0.0, None; self.dist, self.R = 5.0, np.eye(3)
        self.apart, self.want_apart = 1.0, None          # None: the script decides
        self.moving, self.xray = None, getattr(self, "xray", False); self.home(True)
        self.extra, self.lag, self.speed, self.over, self.want_over = 0.0, 0.0, 2, 0.0, 0.0
        self.hand, self.setting, self.astray, self.sway, self.hum = 0.0, None, False, 0.0, 0.0
        self.wound, self.want_wound, self.stem, self.last_setting = 0.0, 0, 0.0, None
        self.pace, self.power, self.moment = 1.0, 0.0, None; self.mechanism()

    def home(self, now=False):
        """Back to where the camera would be by itself."""
        self.going_home = not now
        if now:
            self.Q, self.spin = np.eye(3), np.zeros(2)         # how you have turned it, and the turning still to come
            self.where, self.glide = np.zeros(3), np.zeros(3); self.drift = getattr(self, "drift", np.zeros(3))
            self.zoom, self.want_zoom, self.free = 1.0, 1.0, 0.0

    def travel(self, dt):
        """Fly. The point you look at moves with you, so turning always happens about what is in front of you."""
        key = lambda *k: any(glfw.get_key(self.win, q) == glfw.PRESS for q in k)
        push = np.array([key(glfw.KEY_D) - key(glfw.KEY_A), key(glfw.KEY_E, glfw.KEY_PAGE_UP) - key(glfw.KEY_Q, glfw.KEY_PAGE_DOWN), key(glfw.KEY_W) - key(glfw.KEY_S)], float)
        if push.any(): self.going_home, self.free = False, 1.0
        fast = 2.4 if key(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT) else 1.0
        self.glide += (push * fast - self.glide) * (1 - np.exp(-9 * dt))              # eases in and out
        go = self.glide * dt; self.slide(go[0] * self.dist * .55, go[1] * self.dist * .55)
        self.want_zoom = float(np.clip(self.want_zoom * np.exp(-1.25 * go[2]), .05, 1.9))
        if self.want_zoom <= .0501 and go[2] > 0: self.slide(0, 0, go[2] * .5)        # as close as it gets: keep going, through it
        turn = self.spin * (1 - np.exp(-14 * dt)); self.spin = self.spin - turn
        self.Q = ry(turn[0]) @ rx(turn[1]) @ self.Q
        if self.going_home:
            k = np.exp(-4 * dt); self.drift = self.drift - self.Q.T @ (self.R @ self.where) * (1 - k); self.where, self.want_zoom, self.free = self.where * k, 1 + (self.want_zoom - 1) * k, self.free * k
            w = np.arccos(np.clip((np.trace(self.Q) - 1) / 2, -1, 1))
            if w > 1e-3 and w < np.pi - 1e-2:
                v = np.array([self.Q[2, 1] - self.Q[1, 2], self.Q[0, 2] - self.Q[2, 0], self.Q[1, 0] - self.Q[0, 1]]) / (2 * np.sin(w)); a = w * k
                K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); self.Q = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
            elif w >= np.pi - 1e-2: self.Q = ry(.03) @ self.Q
            elif np.abs(self.where).max() < 1e-3: self.home(True)
        self.zoom += (self.want_zoom - self.zoom) * (1 - np.exp(-9 * dt))
        u, _, v = np.linalg.svd(self.Q); self.Q = u @ v

    def slide(self, right, up, ahead=0.0):
        d = self.R @ (np.clip(self.where + self.R.T @ np.array([right, up, -ahead]), -3.6, 3.6) - self.where)      # as far as there is anything to see
        self.where = self.where + self.R.T @ d; self.drift = self.drift + self.Q.T @ d

    def setup(self):
        rows = _m["rows"]; rows = np.column_stack([rows, rng.random((len(rows), 4))])
        n = SPARE; g = [GLYPHS[i] for i in rng.integers(len(GLYPHS), size=n)]
        spare = np.zeros((n, rows.shape[1])); spare[:, 0] = -1; spare[:, 4] = 1; spare[:, 9] = 1; spare[:, 11] = [t for t, _ in g]; spare[:, 12] = [a for _, a in g]; spare[:, 16:] = rng.random((n, 4))
        data = np.concatenate([rows, spare]).astype(np.float32); self.count = len(data)
        self.vao = glGenVertexArrays(1); glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, glGenBuffers(1)); glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        for i in range(5):
            glEnableVertexAttribArray(i); glVertexAttribPointer(i, 4, GL_FLOAT, False, 80, ctypes.c_void_p(16 * i)); glVertexAttribDivisor(i, 1)
        V, T = _m["V"], _m["T"]; self.tris = T.size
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
        P = np.load(HERE / "panel.npz"); self.panel, self.panel_keys = P, [str(k) for k in P["keys"]]; I = P["image"]
        self.Ppanel = Program(VS_PANEL, FS_PANEL); self.words = self.tex(I.shape[1], I.shape[0], GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR, np.ascontiguousarray(I))
        glGenerateMipmap(GL_TEXTURE_2D); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); self.shown, self.lit = 0.0, np.zeros(24)
        glActiveTexture(GL_TEXTURE0)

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
        """Seconds since midnight, where you are."""
        n = time.time(); L = time.localtime(n); return L.tm_hour * 3600 + L.tm_min * 60 + L.tm_sec + n % 1

    def mechanism(self):
        """Work out every moving part from the one that drives it."""
        G, t, A = GEAR, self.t - INTRO, {}
        shown = self.now() - self.lag; beat = (shown + self.extra) * 5                         # five ticks a second
        n = np.floor(beat); f = beat - n; glide = 1 - smooth(13.2, 14.0, t)                    # while it is being built the train just turns
        # Escapement. The balance swings through the middle once a beat; there its ruby knocks the fork across,
        # the fork lets one tooth go, the wheel jumps half a tooth, and the next tooth is caught on the other side.
        step = n + smooth(.02, .20, f); blur = smooth(12, 45, 5 * self.pace); step = lerp(step, beat, max(glide, blur))      # too fast to see the steps
        alive = smooth(13.7, 15.4, t); swing = lerp(np.sin(np.pi * beat), np.sin(np.pi * self.sway), blur) * alive
        side = 1 if n % 2 else -1; lever = side * (2 * smooth(0, .12, f) - 1) * .105 * (1 - glide)
        A["escape wheel"] = E = step * TAU / 30
        mesh = lambda way, N, a, M: way + np.pi - TAU * (.5 - N * (way - a) / TAU) / M         # a tooth of one meets a gap of the other
        A["fourth wheel"] = mesh(G["fourth_escape"] + np.pi, 7, E, 70)
        A["third wheel"] = mesh(G["third_fourth"] + np.pi, 8, A["fourth wheel"], 60)
        A["centre wheel"] = mesh(G["centre_third"] + np.pi, 10, A["third wheel"], 80)
        A["barrel"] = A["barrel cover"] = mesh(G["barrel_centre"] + np.pi, 12, A["centre wheel"], 84)
        A["pallet fork"], A["balance"], A["roller"], A["hairspring"] = lever, 1.9 * swing, 1.9 * swing, .30 * swing
        A["seconds hand"] = -(step - self.extra * 5) * TAU / 300
        # Hands and motion works: set from twelve to now, through the crown
        self.set = smooth(23.3, 25.8, t); m = ((shown + self.hand) / 60 + 360) % 720 - 360; m *= self.set
        A["cannon pinion"] = A["minute hand"] = A["hand cap"] = -TAU * m / 60
        A["minute wheel"] = mesh(G["cannon_minute"], 12, A["cannon pinion"], 36); A["hour hand"] = -TAU * m / 720
        A["hour wheel"] = mesh(G["minute_hour"], 10, A["minute wheel"], 40)
        A["setting wheel"] = A["setting wheel screw"] = mesh(G["minute_setting"], 36, A["minute wheel"], 15)
        self.pull = smooth(22.8, 23.3, t) - smooth(25.8, 26.1, t)
        if self.setting: self.pull = smooth(0, .4, self.t - self.setting[0]) - smooth(3.1, 3.5, self.t - self.setting[0])
        if self.last_setting is not None and abs(A["setting wheel"] - self.last_setting) < 20: self.stem += (A["setting wheel"] - self.last_setting) * 15 / 16 * (self.pull > .5)
        self.last_setting = A["setting wheel"]
        # Winding: crown, winding pinion, crown wheel, ratchet; the click drops behind every tooth
        q = self.wound; A["ratchet wheel"] = np.radians(158) + TAU / 96 + q * TAU / 48
        for k in ("ratchet screw", "barrel arbor"): A[k] = q * TAU / 48
        A["mainspring"] = A["barrel"]
        A["crown wheel"] = mesh(G["crown_ratchet"] + np.pi, 48, A["ratchet wheel"], 32)
        A["click"] = A["click screw"] = -.13 * np.abs(np.sin(np.pi * q)) ** .7
        turn = self.stem - q * 32 / 22 * TAU / 32
        for k in ("stem", "crown", "winding pinion", "sliding pinion"): A[k] = turn
        A["setting lever"], A["yoke"] = .13 * self.pull, -.22 * self.pull
        self.breath, self.mechanism_now = swing, A
        apart = smooth(0, 1, self.apart) if self.want_apart is not None else None
        self.moment = dict(at=time.perf_counter(), beat=beat, alive=float(alive), wound=self.wound, pull=float(self.pull), set=float(A["setting wheel"] * 15 / TAU * .5) if self.pull > .5 else 0.0,
                           early=float(1 - smooth(11.9, 13.9, t)) if apart is None else 0.0, late=float(1 - smooth(20.6, 23.0, t)) if apart is None else float(apart))
        return A

    def poses(self):
        A = self.mechanism_now; out = np.zeros((len(PARTS), 4, 4), np.float32); t = self.t - INTRO; loose = smooth(-.2, 1.6, t)
        early, late = 1 - smooth(11.9, 13.9, t), 1 - smooth(20.6, 23.0, t)
        self.floating = smooth(0, 1, self.apart) if self.want_apart is not None else early if t < 14 else 0.0
        for i, (p, o) in enumerate(zip(PARTS, ORDER)):
            name, group = p["name"], p["group"]
            a = self.apart if self.want_apart is not None else (early if group == "a" else late) * (loose if name in FIRST else 1)
            x = smooth(0, 1, a * 1.6 - .6 * (1 - o)); lift = p["lift"] * (GAP if self.want_apart is None else .31) * x
            if self.want_apart is None and group == "c": lift *= .55
            on_stem = name in ("stem", "crown", "winding pinion", "sliding pinion"); g = A.get(name, 0.0)
            R = rx(g) if on_stem else rz(g)
            if name == "hairspring": R = R @ np.diag([1 + .07 * self.breath, 1 + .07 * self.breath, 1])
            at = np.array([*p["at"], lift])
            if on_stem:
                out_ = {"stem": .34, "crown": .62, "winding pinion": .20, "sliding pinion": .06}[name]
                at += [out_ * x + self.pull * {"stem": .045, "crown": .045, "sliding pinion": -.036}.get(name, 0), 0, GEAR["stem_z"]]
            elif name.startswith("strap"): at += [0, (1.55 if "top" in name else -1.55) * x, 0]
            elif name.startswith("spring bar"): at += [0, (.25 if "top" in name else -.25) * x, -.075]
            out[i, :3, :3], out[i, :3, 3], out[i, 3, :2] = R, at, (p["start"], p["length"])
        return out

    def update(self, dt):
        self.clock += dt; self.t += dt; t = self.t - INTRO; before = self.moment
        if self.want_apart is not None:
            step = dt / 3.2; self.apart = float(np.clip(self.apart + np.clip(self.want_apart - self.apart, -step, step), 0, 1))
        # the wheels run fast while they are being built, then wait for the balance
        rate = 7 * smooth(0, 2.5, t) * (1 - smooth(11.5, 13.6, t)); self.extra += dt * rate
        if t > 13.6: self.extra += (round(self.extra / .4) * .4 - self.extra) * (1 - np.exp(-6 * dt))
        # Speed. Time itself speeds up or slows down, smoothly, and never rushes to catch up afterwards.
        self.pace = float(np.exp(np.log(self.pace) + (np.log(SPEEDS[self.speed]) - np.log(self.pace)) * (1 - np.exp(-3.5 * dt)))); self.lag += dt * (1 - self.pace)
        if self.speed > 2: self.astray = True
        if self.speed == 2 and abs(self.pace - 1) < .12:
            if self.astray:                                                                      # it ran ahead: carry on ticking, and set the hands right through the crown
                k = round(self.lag / 60) * 60; self.lag -= k; self.extra -= k; self.hand = (self.hand - k + 21600) % 43200 - 21600
                self.setting, self.astray = (self.t, self.hand), False
            self.lag -= float(np.clip(self.lag, -.08 * dt, .08 * dt))                            # a few seconds behind after slow motion: made up so gently that you can't tell
        if self.setting:
            t0, far = self.setting; self.hand = far * (1 - smooth(.5, 3.0, self.t - t0))
            if self.t - t0 > 3.6: self.setting, self.hand = None, 0.0
        self.sway += dt * min(5 * self.pace, 9)
        k = (self.t - WIND) / 5 * STROKES                                                       # five seconds of winding, stroke after stroke
        if 0 < k < STROKES and self.want_apart is None: self.wound = self.want_wound = TEETH * (np.floor(k) + smooth(0, .74, k % 1))
        elif self.t >= WIND + 5: self.wound += np.clip(self.want_wound - self.wound, -1, 26 * dt)
        self.power = float(np.clip(self.wound / (STROKES * TEETH), 0, 1)) if self.t > WIND else 0.0
        self.travel(dt)
        self.over += (self.want_over - self.over) * (1 - np.exp(-3.2 * dt))
        self.mechanism(); self.listen(before, self.moment)

    def listen(self, was, now):
        """What moved since the last frame, and exactly when: each sound is placed between the two frames, not on one."""
        if was is None or now["at"] - was["at"] > .25: return
        span = now["at"] - was["at"]; S = self.sound; slow = self.pace < .5; tag = " slow" if slow else ""
        def crossed(a, b):                                                                     # how far through the frame each whole number was passed
            return [(n, (n - a) / (b - a)) for n in range(int(np.floor(a)) + 1, int(np.floor(b)) + 1)] if 0 < b - a < 4 else []
        loud = now["alive"]
        if self.pace > 9 and loud > .02:
            if self.clock - self.hum > .13: self.hum = self.clock; S.play("whirr", .05 * loud * min(1, self.pace / 60) ** .5)
        elif loud > .02 and now["beat"] - was["beat"] < 1.5:
            loud /= max(1, self.pace) ** .5
            # unlock, impulse, drop. In real time they are thousandths of a second apart; slowed down, they follow what you see.
            for name, phase, gain in (("unlock", 0.0, .16), ("impulse", .07 if slow else .017, .13), ("drop", .19 if slow else .045, .34)):
                for n, f in crossed(was["beat"] - phase, now["beat"] - phase): S.play(name + tag, gain * loud * (1.9 if slow else 1), .12 if n % 2 else -.12, was["at"] + f * span)
            if slow:
                for n, f in crossed(was["beat"] + .28, now["beat"] + .28): S.play("swing", .20 * loud, -.3 if n % 2 else .3, was["at"] + f * span)
        for n, f in crossed(was["wound"] - .02, now["wound"] - .02): S.play("click", .30 + .05 * (n % 3 == 0), -.2, was["at"] + f * span)          # the click drops behind a tooth
        for n, f in crossed(min(was["set"], now["set"]), max(was["set"], now["set"]))[:2]: S.play("set", .07, .25, was["at"] + f * span)
        for level in (.5,):
            if (was["pull"] - level) * (now["pull"] - level) < 0: S.play("crown", .34, .3, now["at"])
        for a, b, g in ((was["early"], now["early"], .22), (was["late"], now["late"], .34)):
            if a > .004 >= b: S.play("close", g, 0, now["at"])


    def draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        if w < 2 or h < 2: return
        if self.size != (w, h): self.resize(w, h)
        tilt, turn, dist, high, over = shot(self.t); over += self.over
        if self.want_apart is not None:
            a = smooth(0, 1, self.apart); tilt, turn, dist, high = tilt + 1.0 * a, turn + .45 * a, dist + 5.3 * a, high - .72 * a
        idle = smooth(END - 2, END + 3, self.t) * (1 - self.free); turn += idle * .20 * np.sin(self.clock * .22); tilt += idle * .06 * np.sin(self.clock * .27)
        dist *= self.zoom * max(1, .80 * h / w)
        R = self.Q @ rx(-tilt) @ rz(turn * smooth(0, .5, tilt)) @ ry(turn * (1 - smooth(0, .5, tilt))) @ ry(over)
        self.R, self.dist = R, dist
        aim = np.array([.40, .17, 0]) * (1 - smooth(5.6, 9.0, self.t))                               # during the winding, look at barrel and crown
        shift, eye = np.array([0, 0, -high]) - self.where - aim, np.array([0, 0, dist]); view = np.eye(4); view[2, 3] = -dist
        lamp = LAMP.copy(); lamp[:3, 3] += LAMP[:3, :3] @ (R @ (self.where + aim))                      # the lamp stays with the watch, not with you
        n, f = .02, 40.; proj = np.array([[h / w / FOV, 0, 0, 0], [0, 1 / FOV, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)], [0, 0, -1, 0]])
        self.bind(0, self.pose); glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, len(PARTS), GL_RGBA, GL_FLOAT, self.poses())
        self.bind(2, self.tiles); self.bind(3, 0)
        both = dict(uPose=0, uTurn=R, uShift=shift, uT=self.t)
        glEnable(GL_DEPTH_TEST); glDepthMask(True); glDisable(GL_BLEND)
        glBindVertexArray(self.skin)
        glBindFramebuffer(GL_FRAMEBUFFER, self.shadow_fb); glViewport(0, 0, 1536, 1536); glClear(GL_DEPTH_BUFFER_BIT)
        self.Pskin.use(**both, uView=np.eye(4), uProj=lamp); glDrawElements(GL_TRIANGLES, self.tris, GL_UNSIGNED_INT, None)
        glBindFramebuffer(GL_FRAMEBUFFER, self.targets[0][0]); glViewport(0, 0, w, h); glClearColor(0, 0, 0, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self.xray:
            glColorMask(False, False, False, False); self.Pskin.use(uView=view, uProj=proj); glDrawElements(GL_TRIANGLES, self.tris, GL_UNSIGNED_INT, None); glColorMask(True, True, True, True)
        self.bind(3, self.shadow); glDepthMask(False); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindVertexArray(self.vao)
        self.P.use(**both, uTiles=2, uShadow=3, uLamp=lamp, uDrift=self.drift, uSpring=float(NAME["mainspring"]), uPower=smooth(0, 1, self.power), uCoil=GEAR["spring"], uRoom=self.Q, uThrough=float(self.xray), uView=view, uProj=proj, uEye=eye, uKey=KEY, uClock=self.clock, uReach=dist * FOV * max(w / h, 1) * 1.18, uSoft=.65 * self.floating)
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
        self.shown += (float(self.help) - self.shown) * .12
        if self.shown > .01:                                                                    # the controls, top right; what is switched on glows
            now = {"T": self.speed == 0, "\u2190  \u2192": self.speed != 2, "X": self.xray, "M": not self.sound.on, "Space": bool(self.want_apart), "B": bool(self.want_over), "C": self.wound < self.want_wound - .01}
            self.lit += (np.array([float(now.get(k, False)) for k in self.panel_keys] + [0.0] * (24 - len(self.panel_keys))) - self.lit) * .15
            pw, ph = self.panel["size"]; z = min(max(1.0, glfw.get_window_content_scale(self.win)[0]), h * .92 / ph, w * .45 / pw); x1, y1 = w - 14 * z, h - 16 * z
            tops = np.concatenate([self.panel["tops"], np.full(24 - len(self.panel["tops"]), 9.0)])
            self.bind(4, self.words); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            self.Ppanel.use(uA=4, uBox=np.array([(x1 - pw * z) / w, (y1 - ph * z) / h, x1 / w, y1 / h]) * 2 - 1, uTop=tops, uLit=self.lit, uRow=float(self.panel["row"]), uShow=self.shown, uVol=self.sound.volume if self.sound.on else 0.0, uSpeed=float(self.speed),
                            uSpeedRow=float(self.panel["tops"][self.panel_keys.index("\u2190  \u2192")] + self.panel["row"] * .48), uVolRow=float(self.panel["tops"][self.panel_keys.index("\u2191  \u2193")] + self.panel["row"] * .48))
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4); glDisable(GL_BLEND)

    # --- mouse and keys

    def on_mouse_button(self, win, button, action, mods):
        at = glfw.get_cursor_pos(win) if action == glfw.PRESS else None
        if button == glfw.MOUSE_BUTTON_LEFT: self.down = at
        elif button == glfw.MOUSE_BUTTON_RIGHT: self.moving = at

    def on_cursor_pos(self, win, x, y):
        if self.moving:                                      # the point under the cursor stays under it
            k = 2 * self.dist * FOV / glfw.get_window_size(win)[1]; self.slide((self.moving[0] - x) * k, (y - self.moving[1]) * k); self.moving = (x, y); self.free, self.going_home = 1.0, False
        if not self.down: return
        dx, dy = x - self.down[0], y - self.down[1]; self.down = (x, y)
        self.spin = self.spin + [dx * .006, dy * .006]; self.free, self.going_home = 1.0, False

    def loudness(self, v=None):
        """Change the volume, or read the one used last time."""
        note = HERE / "volume.txt"
        try:
            if v is None: v = float(note.read_text())
            else: note.write_text(f"{min(max(v, 0), 1):.2f}")
        except (OSError, ValueError): pass
        if v is not None and v == v: self.sound.volume, self.sound.on = float(min(max(v, 0), 1)), True

    def skip(self):
        self.t, self.extra, self.want_wound = END, round(self.extra / .4) * .4, STROKES * TEETH; self.wound, self.moment = self.want_wound, None; self.mechanism()

    def on_scroll(self, win, dx, dy): self.want_zoom, self.going_home, self.free = float(np.clip(self.want_zoom * np.exp(-dy * .12), .05, 1.9)), False, 1.0

    def on_key(self, win, key, code, action, mods):
        if action == glfw.RELEASE or action == glfw.REPEAT and key not in (glfw.KEY_UP, glfw.KEY_DOWN): return
        if key == glfw.KEY_ESCAPE: glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_R: self.restart()
        elif key == glfw.KEY_SPACE:
            if self.t < END - 1: self.skip()
            else:
                if self.want_apart is None: self.apart = 0.0
                self.want_apart = 0.0 if (self.want_apart or 0) > .5 else 1.0
        elif key == glfw.KEY_C:
            if self.t > WIND + 5: self.want_wound = min(self.want_wound + TEETH, self.wound + 3 * TEETH)
        elif key == glfw.KEY_T: self.speed = 2 if self.speed < 2 else 0
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            if self.t > INTRO + 16: self.speed = int(np.clip(self.speed + (1 if key == glfw.KEY_RIGHT else -1), 0, len(SPEEDS) - 1))
        elif key in (glfw.KEY_UP, glfw.KEY_DOWN): self.loudness(self.sound.volume + (.05 if key == glfw.KEY_UP else -.05))
        elif key == glfw.KEY_X: self.xray = not self.xray
        elif key == glfw.KEY_H: self.home()
        elif key == glfw.KEY_M: self.sound.on = not self.sound.on
        elif key == glfw.KEY_TAB: self.help = not self.help
        elif key == glfw.KEY_B: self.want_over = 0.0 if self.want_over else np.pi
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
