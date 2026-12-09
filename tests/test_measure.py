"""Pedal measuring kit (parametric_nam/measure.py), on synthetic pedals."""
import pathlib
import sys

import numpy as np
import pytest
from scipy.signal import lfilter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from parametric_nam import measure as ms  # noqa: E402

SR = ms.SR


@pytest.fixture(scope="module")
def sig():
    return ms.make_signal(SR, -30.0)


def loop(x, delay=1234, gain_db=-1.5, invert=False):
    """A reamp loop: latency, a little level loss, a gentle high cut, noise."""
    y = np.concatenate([np.zeros(delay), x, np.zeros(SR)])
    y = lfilter([0.2], [1, -0.8], y) * ms._db(gain_db)
    y += np.random.default_rng(1).standard_normal(len(y)) * 1e-5
    return -y if invert else y


def peaking(x, f0, gain_db, q):
    """RBJ peaking EQ: a pedal with one resonant peak."""
    A = 10 ** (gain_db / 40); w = 2 * np.pi * f0 / SR; al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]; a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return lfilter(b, a, x)


def test_signal_map_matches_audio(sig):
    x, m = sig
    assert len(x) / SR == pytest.approx(m["total_s"])
    names = [s["name"] for s in m["sections"]]
    assert names[:4] == ["silence", "blip", "sweep", "pink"]
    assert [n for n in names if n.startswith("step")] == ["step%+d" % d for d in ms.STEP_DB]
    assert np.max(np.abs(x)) < 0.6
    st = ms._section(m, "step-6")
    seg = x[int((st["start"] + 0.2) * SR):int((st["start"] + 0.8) * SR)]
    assert 20 * np.log10(np.max(np.abs(seg))) == pytest.approx(-6, abs=0.1)


def test_finds_a_resonant_peak_through_the_loop(sig):
    x, m = sig
    byp = loop(x)
    take = loop(peaking(x, 800, 12, 2.0))
    lag, pol, problems = ms.check_bypass(byp, x, m, SR)
    assert not problems and abs(lag - 1234) <= 8  # the loop's high cut adds a few samples
    r = ms.analyze_take("peak", take, byp, lag, pol, x, m, SR)
    assert r.peak_hz == pytest.approx(800, rel=0.05)
    assert r.peak_db == pytest.approx(12, abs=0.7)
    assert 2.0 < r.q < 6.0  # peak over its -3 dB-from-peak width (narrower than the EQ's design Q)
    assert r.polarity == 1 and not r.warnings


def test_polarity_is_against_bypass_not_against_the_file(sig):
    x, m = sig
    byp = loop(x, invert=True)  # this loop flips polarity
    lag, pol, _ = ms.check_bypass(byp, x, m, SR)
    same = ms.analyze_take("same", loop(x, invert=True), byp, lag, pol, x, m, SR)
    flipped = ms.analyze_take("flip", loop(-x, invert=True), byp, lag, pol, x, m, SR)
    assert same.polarity == 1 and flipped.polarity == -1


def test_level_steps_show_a_clipping_pedal(sig):
    x, m = sig
    byp = loop(x)
    take = loop(np.tanh(x * 8) / 8 * 2)  # +6 dB clean gain, clips at the top steps
    lag, pol, _ = ms.check_bypass(byp, x, m, SR)
    r = ms.analyze_take("clip", take, byp, lag, pol, x, m, SR)
    lows, highs = r.steps[0], r.steps[-1]
    assert lows[1] == pytest.approx(6, abs=0.5) and lows[2] < 1.0
    assert highs[1] < lows[1] - 3 and highs[2] > 5


def test_a_bypass_with_nothing_on_it_is_refused(sig):
    x, m = sig
    dead = np.random.default_rng(2).standard_normal(len(x) + SR) * 1e-4
    _, _, problems = ms.check_bypass(dead, x, m, SR)
    assert problems and "does not match" in problems[0]


def test_cli_round_trip(tmp_path, capsys):
    import soundfile as sf
    sig_path = tmp_path / "test-signal.wav"
    assert ms.main(["signal", "--out", str(sig_path)]) == 0
    x, _ = sf.read(str(sig_path))
    sf.write(str(tmp_path / "bypass.wav"), loop(x), SR, subtype="PCM_24")
    sf.write(str(tmp_path / "boost.wav"), loop(x * 2), SR, subtype="PCM_24")
    csv = tmp_path / "curves.csv"
    assert ms.main(["analyze", "--signal", str(sig_path), "--bypass", str(tmp_path / "bypass.wav"),
                    "--csv", str(csv), str(tmp_path / "boost.wav")]) == 0
    out = capsys.readouterr().out
    assert "bypass ok" in out and "boost" in out
    assert csv.read_text().splitlines()[0] == "hz,boost"
