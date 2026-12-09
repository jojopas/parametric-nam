"""Measure an effect pedal (or any box in a reamp loop) against its own bypass.

Two steps:

    python -m parametric_nam.measure signal --out test-signal.wav
    # reamp the file through the loop: once in bypass, then once per setting
    python -m parametric_nam.measure analyze --signal test-signal.wav \
        --bypass takes/bypass.wav takes/heel.wav takes/toe.wav

Every reading is the take divided by the bypass take, so the loop's own
latency, level and colour (interface, reamp box, cables) cancel out. What is
left is the pedal. See docs/MEASURING.md for the method.
Not for reverbs or delays: their tails spill into the next section.

The test signal, in order (times are in the JSON map written next to it):
  silence      noise floor and hum
  blip         1 kHz sync blip
  sweep        log sine sweep, the frequency response
  pink         pink noise, the response under a broadband signal
  steps        1 kHz tone in 6 dB steps, the gain and distortion against level
  blip, tail   closing blip, room for the loop's latency
"""
from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

SR = 48000
STEP_DB = list(range(-48, -5, 6))  # -48 .. -6 dBFS, 8 steps
STEP_S = 1.0
STEP_GAP_S = 0.25


# ---------------------------------------------------------------- signal

def _db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def _fade(y: np.ndarray, sr: int, ms: float) -> np.ndarray:
    r = max(1, int(sr * ms / 1000))
    y = y.copy()
    y[:r] *= np.linspace(0, 1, r)
    y[-r:] *= np.linspace(1, 0, r)
    return y


def _blip(sr: int) -> np.ndarray:
    t = np.arange(int(0.05 * sr)) / sr
    return _db(-20) * np.sin(2 * np.pi * 1000 * t) * np.hanning(len(t))


def _sweep(sr: int, sec: float, f1: float, f2: float, level_db: float) -> np.ndarray:
    t = np.arange(int(sec * sr)) / sr
    k = sec / np.log(f2 / f1)
    return _fade(_db(level_db) * np.sin(2 * np.pi * f1 * k * (np.exp(t / k) - 1)), sr, 20)


def _pink(sr: int, sec: float, rms_db: float, seed: int = 7) -> np.ndarray:
    n = int(sec * sr)
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / sr)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    X[(f < 25) | (f > 18000)] = 0
    y = np.fft.irfft(X, n)
    y *= _db(rms_db) / np.sqrt(np.mean(y ** 2))
    return _fade(y, sr, 50)


def _tone(sr: int, freq: float, level_db: float, sec: float) -> np.ndarray:
    t = np.arange(int(sec * sr)) / sr
    return _fade(_db(level_db) * np.sin(2 * np.pi * freq * t), sr, 10)


def make_signal(sr: int = SR, level_db: float = -30.0,
                sweep: tuple[float, float] = (30.0, 15000.0)) -> tuple[np.ndarray, dict]:
    """The test signal and its map. level_db sets the sweep peak and the pink
    noise RMS; lower it for pedals with a lot of gain at a peak (a wah can add
    over 20 dB at its peak, so use about -40 for one)."""
    parts: list[tuple[str, np.ndarray]] = [
        ("silence", np.zeros(sr)),
        ("blip", _blip(sr)),
        ("gap", np.zeros(int(0.95 * sr))),
        ("sweep", _sweep(sr, 10.0, sweep[0], sweep[1], level_db)),
        ("gap", np.zeros(int(0.5 * sr))),
        ("pink", _pink(sr, 5.0, level_db - 6)),
        ("gap", np.zeros(int(0.5 * sr))),
    ]
    for i, lv in enumerate(STEP_DB):
        parts.append(("step%+d" % lv, _tone(sr, 1000.0, lv, STEP_S)))
        parts.append(("gap", np.zeros(int(STEP_GAP_S * sr))))
    parts += [("blip", _blip(sr)), ("tail", np.zeros(int(1.5 * sr)))]

    sections, t = [], 0
    for name, seg in parts:
        if name != "gap":
            sections.append({"name": name, "start": t / sr, "length": len(seg) / sr})
        t += len(seg)
    m = {"sr": sr, "level_db": level_db, "sweep_hz": list(sweep),
         "steps_db": STEP_DB, "step_hz": 1000.0, "sections": sections,
         "total_s": t / sr}
    return np.concatenate([p for _, p in parts]), m


def write_signal(out: pathlib.Path, sr: int = SR, level_db: float = -30.0) -> dict:
    import soundfile as sf
    x, m = make_signal(sr, level_db)
    sf.write(str(out), x, sr, subtype="PCM_24")
    out.with_suffix(".json").write_text(json.dumps(m, indent=2))
    return m


# ---------------------------------------------------------------- analysis

def load(path: pathlib.Path, channel: int = 0) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(str(path), always_2d=True)
    return x[:, channel].astype(np.float64), sr


def align(take: np.ndarray, signal: np.ndarray) -> tuple[int, int, float]:
    """Latency in samples, polarity (+1 / -1) and peak normalised correlation of
    a take against the signal it was played from."""
    n = len(take) + len(signal)
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.fft.rfft(take, nfft) * np.conj(np.fft.rfft(signal, nfft)), nfft)
    c = np.concatenate([c[-(len(signal) - 1):], c[:len(take)]])  # lags -(len(signal)-1) .. len(take)-1
    i = int(np.argmax(np.abs(c)))
    lag = i - (len(signal) - 1)
    norm = np.sqrt(np.sum(take ** 2) * np.sum(signal ** 2)) + 1e-30
    return lag, int(np.sign(c[i]) or 1), float(abs(c[i]) / norm)


def _section(m: dict, name: str) -> dict:
    return next(s for s in m["sections"] if s["name"] == name)


def _cut(x: np.ndarray, sr: int, lag: int, start: float, length: float, trim: float = 0.0) -> np.ndarray:
    a = lag + int((start + trim) * sr)
    b = lag + int((start + length - trim) * sr)
    out = np.zeros(b - a)
    lo, hi = max(a, 0), min(b, len(x))
    if hi > lo:
        out[lo - a:hi - a] = x[lo:hi]
    return out


GRID = np.exp(np.linspace(np.log(40), np.log(12000), 200))


def response(take: np.ndarray, bypass: np.ndarray, sr: int = SR) -> np.ndarray:
    """|H| in dB on GRID (1/12-octave bands) of take against bypass. Both are
    the same section of the signal, already aligned."""
    A, B = np.fft.rfft(take), np.fft.rfft(bypass)
    F = np.fft.rfftfreq(len(take), 1 / sr)
    out = []
    for f in GRID:
        k = (F > f * 2 ** (-1 / 24)) & (F < f * 2 ** (1 / 24))
        pa, pb = np.sum(np.abs(A[k]) ** 2), np.sum(np.abs(B[k]) ** 2)
        out.append(10 * np.log10((pa + 1e-30) / (pb + 1e-30)))
    return np.array(out)


def thd(x: np.ndarray, sr: int, f0: float, harmonics: int = 10) -> float:
    """Total harmonic distortion in percent of a steady tone."""
    w = x * np.hanning(len(x))
    P = np.abs(np.fft.rfft(w)) ** 2
    F = np.fft.rfftfreq(len(x), 1 / sr)

    def band(f):
        return np.sum(P[(F > f - 15) & (F < f + 15)])

    fund = band(f0)
    harm = sum(band(f0 * h) for h in range(2, harmonics + 1) if f0 * h < sr / 2 - 100)
    return float(100 * np.sqrt(harm / (fund + 1e-30)))


@dataclass
class Reading:
    name: str
    latency: int
    polarity: int
    match: float
    curve: np.ndarray
    peak_hz: float
    peak_db: float
    width_hz: tuple[float, float]
    q: float
    pink_db: float
    steps: list[tuple[int, float, float]] = field(default_factory=list)  # (in dBFS, gain dB, THD %)
    warnings: list[str] = field(default_factory=list)


def check_bypass(bypass: np.ndarray, signal: np.ndarray, m: dict, sr: int) -> tuple[int, int, list[str]]:
    """Align the bypass take and say whether it is fit to divide by. A bypass
    that does not resemble the signal (nothing came back, wrong input, a cable
    missing) makes every reading meaningless."""
    lag, pol, _ = align(bypass, signal)
    s = _section(m, "sweep")
    a = _cut(bypass, sr, lag, s["start"], s["length"], 0.1)
    b = _cut(signal, sr, 0, s["start"], s["length"], 0.1)
    corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    lvl = 20 * np.log10((np.std(a) + 1e-30) / (np.std(b) + 1e-30))
    problems = []
    if abs(corr) < 0.5:
        problems.append("bypass take does not match the test signal (correlation %.2f): "
                        "check the cables and the input you recorded" % corr)
    if lvl < -30:
        problems.append("bypass take is %.0f dB under the signal: did anything come back?" % lvl)
    if lag < 0:
        problems.append("bypass take starts after the signal: record from before playback starts")
    return lag, pol, problems


def analyze_take(name: str, take: np.ndarray, bypass: np.ndarray, byp_lag: int, byp_pol: int,
                 signal: np.ndarray, m: dict, sr: int) -> Reading:
    lag, pol, match = align(take, signal)
    pol *= byp_pol  # against the bypass, so the loop's own polarity cancels
    warn = []
    if abs(lag - byp_lag) > sr // 100:
        warn.append("latency differs from bypass by %d samples (the loop changed?)" % (lag - byp_lag))
    s = _section(m, "sweep")
    h = response(_cut(take, sr, lag, s["start"], s["length"], 0.1),
                 _cut(bypass, sr, byp_lag, s["start"], s["length"], 0.1), sr)
    i = int(np.argmax(h))
    # -3 dB band: walk out from the peak while the curve stays within 3 dB
    lo = i
    while lo > 0 and h[lo - 1] > h[i] - 3:
        lo -= 1
    hi = i
    while hi < len(h) - 1 and h[hi + 1] > h[i] - 3:
        hi += 1
    width = (float(GRID[lo]), float(GRID[hi]))
    q = float(GRID[i] / max(width[1] - width[0], 1e-9))
    p = _section(m, "pink")
    pt = _cut(take, sr, lag, p["start"], p["length"], 0.2)
    pb = _cut(bypass, sr, byp_lag, p["start"], p["length"], 0.2)
    pink = float(20 * np.log10((np.std(pt) + 1e-30) / (np.std(pb) + 1e-30)))
    steps = []
    for lv in m["steps_db"]:
        st = _section(m, "step%+d" % lv)
        a = _cut(take, sr, lag, st["start"], st["length"], 0.15)
        b = _cut(bypass, sr, byp_lag, st["start"], st["length"], 0.15)
        g = 20 * np.log10((np.std(a) + 1e-30) / (np.std(b) + 1e-30))
        steps.append((lv, float(g), thd(a, sr, m["step_hz"])))
    if max(abs(x) for x in (take.max(), take.min())) > 0.99:
        warn.append("take reaches full scale: it may have clipped at the interface")
    return Reading(name, lag, pol, match, h, float(GRID[i]), float(h[i]), width, q, pink, steps, warn)


def report(r: Reading) -> str:
    lines = ["%s" % r.name,
             "  response  peak %.0f Hz at %+.1f dB, -3 dB from %.0f to %.0f Hz (Q %.1f)"
             % (r.peak_hz, r.peak_db, r.width_hz[0], r.width_hz[1], r.q),
             "            at 100 Hz %+.1f, 1 kHz %+.1f, 5 kHz %+.1f dB; pink noise %+.1f dB"
             % tuple([r.curve[np.argmin(abs(GRID - f))] for f in (100, 1000, 5000)] + [r.pink_db]),
             "  level     " + "  ".join("%d:%+.1f dB/%.1f%%" % s for s in r.steps),
             "  polarity  %s against bypass, latency %d samples" % ("same" if r.polarity > 0 else "inverted", r.latency)]
    lines += ["  warning   " + w for w in r.warnings]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m parametric_nam.measure", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("signal", help="write the test signal and its JSON map")
    s.add_argument("--out", type=pathlib.Path, default=pathlib.Path("test-signal.wav"))
    s.add_argument("--sr", type=int, default=SR)
    s.add_argument("--level", type=float, default=-30.0, help="sweep level in dBFS (default -30)")
    a = sub.add_parser("analyze", help="read takes against the bypass take")
    a.add_argument("--signal", type=pathlib.Path, required=True, help="the test signal (its .json must sit next to it)")
    a.add_argument("--bypass", type=pathlib.Path, required=True)
    a.add_argument("--channel", type=int, default=0, help="input channel of the takes (0 = first)")
    a.add_argument("--csv", type=pathlib.Path, help="write every take's response curve here")
    a.add_argument("takes", type=pathlib.Path, nargs="+")
    args = ap.parse_args(argv)

    if args.cmd == "signal":
        m = write_signal(args.out, args.sr, args.level)
        print("wrote %s (%.1f s) and %s" % (args.out, m["total_s"], args.out.with_suffix(".json")))
        return 0

    m = json.loads(args.signal.with_suffix(".json").read_text())
    signal, sr = load(args.signal)
    bypass, sr_b = load(args.bypass, args.channel)
    if sr_b != sr:
        ap.error("bypass is %d Hz, signal is %d Hz" % (sr_b, sr))
    byp_lag, byp_pol, problems = check_bypass(bypass, signal, m, sr)
    if problems:
        print("bypass take is not usable:\n  " + "\n  ".join(problems))
        return 2
    print("bypass ok: loop latency %d samples\n" % byp_lag)
    readings = []
    for t in args.takes:
        x, sr_t = load(t, args.channel)
        if sr_t != sr:
            print("%s: %d Hz, signal is %d Hz, skipped" % (t.name, sr_t, sr))
            continue
        r = analyze_take(t.stem, x, bypass, byp_lag, byp_pol, signal, m, sr)
        readings.append(r)
        print(report(r) + "\n")
    if args.csv and readings:
        rows = ["hz," + ",".join(r.name for r in readings)]
        rows += ["%.1f," % f + ",".join("%.2f" % r.curve[k] for r in readings) for k, f in enumerate(GRID)]
        args.csv.write_text("\n".join(rows) + "\n")
        print("wrote", args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
