"""The sounds of the watch, all made here from scratch: nothing is recorded.

A Swiss lever tick is three sounds a few thousandths of a second apart:
    unlock    the ruby on the balance strikes the fork
    impulse   a tooth slides across the pallet stone and pushes
    drop      the next tooth lands on the other stone: the loudest
In slow motion they come apart, and everything drops in pitch, as if the watch were huge.
"""
import collections, threading, time
import numpy as np

RATE, LATE = 48000, .045                     # every sound is played this long after it happens, so each lands on the exact sample
_rng = np.random.default_rng(3)


def _air(n, low, high):
    """Noise between two pitches."""
    f = np.fft.rfft(_rng.normal(size=n)); q = np.fft.rfftfreq(n, 1 / RATE)
    f *= 1 / (1 + (low / np.maximum(q, 1)) ** 4) / (1 + (q / high) ** 4); y = np.fft.irfft(f, n); return y / np.abs(y).max()


def _strike(tones, noise=(.4, .0012, 2500, 14000), length=.09, slow=1.0, room=.10):
    """Small hard metal being hit. tones: pitch, loudness, how long it rings. slow: how many times bigger it seems."""
    n = int(RATE * (length * slow + room * min(slow, 4) * 3)); t = np.arange(n) / RATE; y = np.zeros(n)
    for f, a, d in tones: y += a * np.sin(TAU * f / slow * t + _rng.random() * 6) * np.exp(-t / (d * slow))
    a, d, lo, hi = noise; y += a * _air(n, lo / slow, hi / slow) * np.exp(-t / (d * slow))
    y *= 1 - np.exp(-t / (.00012 * slow))
    # the case and the glass answer
    m = int(RATE * room * min(slow, 4) * 2.5); r = _air(m, 500 / slow ** .5, 6500 / slow ** .5) * np.exp(-np.arange(m) / RATE / (room * min(slow, 4) * .45)); r[: int(.004 * RATE)] = 0
    s = np.fft.rfft(y, n + m); w = np.fft.irfft(s * np.fft.rfft(r, n + m), n + m)[:n]
    y = y / np.abs(y).max() + (.16 if slow == 1 else .34) * w / (np.abs(w).max() + 1e-9)
    y[-400:] *= np.linspace(1, 0, 400)
    return (y / np.abs(y).max()).astype(np.float32)


TAU = 2 * np.pi


def _bank():
    B = {}
    for name, k in (("", 1.0), (" slow", 5.5)):
        B["unlock" + name] = [_strike([(5200 * v, .7, .0022), (7900 * v, .5, .0014), (3300 * v, .35, .003)], (.35, .0007, 3000, 14000), .03, k) for v in (1, 1.05)]
        B["impulse" + name] = [_strike([(4300 * v, .5, .0026), (6600 * v, .5, .0016), (9800 * v, .25, .001)], (.55, .0016, 3500, 15000), .03, k) for v in (1, .96)]
        B["drop" + name] = [_strike([(2650 * v, .8, .0085), (4120 * v, .9, .0060), (6050 * v, .6, .0036), (8800 * v, .35, .0020), (1180 * v, .38, .012)], (.5, .0009, 2500, 14000), .06, k) for v in (1, .93)]
    B["click"] = [_strike([(3100 * v, .9, .0060), (4700 * v, .8, .0045), (7300 * v, .5, .0026), (1500 * v, .5, .0080)], (.6, .0012, 2000, 13000), .05) for v in (1, 1.03, .97, 1.06)]
    B["click slow"] = [_strike([(3100, .9, .006), (4700, .8, .0045), (1500, .5, .008)], (.6, .0012, 2000, 13000), .05, 5.5)]
    B["crown"] = [_strike([(1250, .9, .011), (2300, .7, .008), (3900, .4, .004)], (.5, .002, 900, 8000), .07)]
    B["set"] = [_strike([(4100 * v, .5, .002), (2500 * v, .4, .003)], (.7, .001, 2500, 9000), .02) for v in (1, 1.08, .94)]
    B["close"] = [_strike([(420, 1.0, .040), (980, .7, .028), (1730, .5, .020), (3100, .3, .010)], (.5, .004, 500, 7000), .22, 1.0, .16)]
    n = int(RATE * .30); t = np.arange(n) / RATE; B["whirr"] = [(_air(n, 1500, 5200) * np.sin(np.pi * t / .30) ** 2 * (.65 + .35 * np.sin(TAU * f * t))).astype(np.float32) for f in (83, 90, 97)]      # the train running fast
    n = int(RATE * 1.6); t = np.arange(n) / RATE; B["swing"] = [(_air(n, 140, 520) * np.sin(np.pi * t / 1.6) ** 3).astype(np.float32)]     # the balance going by, in slow motion
    return B


class Sound:
    """Quietly does nothing if this computer has no sound."""
    def __init__(self):
        self.volume = .3                       # 0 to 1; the up and down arrows change it
        self.on, self.live, self.waiting, self.playing, self.lock, self.turn = True, False, [], [], threading.Lock(), 0
        self.bank, self.level, self.origin = {}, 0.0, None
        self.log = collections.deque(maxlen=400)
        threading.Thread(target=self._open, daemon=True).start()

    def _open(self):
        self.bank = _bank()
        try:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=RATE, channels=2, dtype="float32", latency="low", callback=self._fill); self.stream.start(); self.live = True
        except Exception as e: self.why = e

    def play(self, name, gain=1.0, pan=0.0, at=None):
        """at: when it happened, on time.perf_counter()."""
        if not self.on or name not in self.bank: return
        at = time.perf_counter() if at is None else at; self.log.append((at, name))
        if not self.live: return
        v = self.bank[name]; self.turn += 1
        with self.lock:
            if len(self.waiting) < 64: self.waiting.append((at + LATE, v[self.turn % len(v)], gain * (1 - .5 * max(pan, 0)), gain * (1 + .5 * min(pan, 0))))

    def _fill(self, out, frames, info, status):
        self.mix(out, frames, time.perf_counter())

    def mix(self, out, frames, now):
        # this buffer's place in time: count samples, and lean gently towards the clock so it never drifts
        if self.origin is None or abs(self.origin - now) > .08: self.origin = now
        start = self.origin; self.origin += frames / RATE; self.origin += (now + frames / RATE - self.origin) * .01
        with self.lock:
            due = [w for w in self.waiting if w[0] < start + frames / RATE]; self.waiting = [w for w in self.waiting if w[0] >= start + frames / RATE]
        for at, y, l, r in due: self.playing.append([y, -max(0, int((at - start) * RATE)), l, r])
        mix = np.zeros((frames, 2), np.float32); keep = []
        for p in self.playing[-40:]:
            y, i, l, r = p; a = max(0, -i); n = min(frames - a, len(y) - max(i, 0))
            if n > 0: s = y[max(i, 0): max(i, 0) + n]; mix[a:a + n, 0] += s * l; mix[a:a + n, 1] += s * r
            p[1] = i + frames
            if p[1] < len(y): keep.append(p)
        self.playing = keep; want = 1.35 * self.volume ** 1.7 if self.on else 0.0
        mix *= np.linspace(self.level, want, frames, dtype=np.float32)[:, None]; self.level = want
        out[:] = np.tanh(mix)
