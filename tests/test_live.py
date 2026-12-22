import sys
from types import SimpleNamespace

import numpy as np
import pytest

from clear_my_ears import live
from clear_my_ears.engine import Engine

HOP = live.HOP


@pytest.fixture
def card(noisy):
    """What a sound card delivers: stereo int32."""
    x = (np.stack((noisy, noisy * 0.5), axis=1)[: HOP * 60].astype(np.float64) * 2**31).astype(np.int32)
    x[HOP * 5, 0], x[HOP * 5, 1] = 2**31 - 1, -(2**31)  # full scale survives too
    return x


def play(x, states):
    blocks = iter([x[i : i + HOP] for i in range(0, len(x), HOP)])
    states = iter([states[0]] + states)  # pump looks once before the first block
    written = []
    hops = live.pump(lambda n: next(blocks, None), written.append, Engine(2), lambda: next(states), lambda: True)
    assert hops == len(x) // HOP
    assert all(b.shape == (HOP, 2) and b.dtype == np.int32 for b in written)  # one out per one in: no drift
    return np.concatenate(written)


def test_passthrough_is_exact_and_undelayed(card):
    np.testing.assert_array_equal(play(card, [False] * 60), card)


def test_switching_between_cleaning_and_passthrough(card):
    out = play(card, [True] * 20 + [False] * 20 + [True] * 20)
    expected = Engine(2).process(card / 2.0**31).astype(np.float64) * 2**31
    # Cleaning matches an engine that was never interrupted, before and after passthrough.
    for part in (slice(0, HOP * 20), slice(HOP * 41, HOP * 60)):
        np.testing.assert_allclose(out[part], np.clip(expected[part], -(2**31), 2**31 - 1), atol=1)
    np.testing.assert_array_equal(out[HOP * 21 : HOP * 40], card[HOP * 21 : HOP * 40])


def test_switching_does_not_click():
    t = np.arange(HOP * 60) / 48000
    x = (np.stack([0.3 * np.sin(2 * np.pi * 100 * t)] * 2, axis=1) * 2**31).astype(np.int32)
    out = play(x, [True] * 20 + [False] * 20 + [True] * 20) / 2**31
    steps = np.abs(np.diff(out[:, 0]))
    steady = np.abs(np.diff(x[:, 0] / 2**31)).max()
    for hop in (20, 40):
        assert steps[HOP * hop - 2 : HOP * (hop + 1) + 2].max() < 2 * steady


def test_cleaned_peaks_clip_instead_of_wrapping():
    loud = SimpleNamespace(process=lambda x: np.full(x.shape, 1.5, np.float32) * np.sign(x).astype(np.float32))
    x = np.full((HOP, 2), 1000, np.int32)
    x[:, 1] = -1000
    out = live.Switcher(loud).process(x, True)
    assert (out[:, 0] == 2**31 - 1).all() and (out[:, 1] == -(2**31)).all()


def test_run_opens_an_exact_stream_and_reports_both_delays(card, monkeypatch, capsys):
    written, opened = [], {}

    class Stream:
        latency = (0.010, 0.010)

        def __init__(self, **kw):
            opened.update(kw)

        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
        read = lambda self, n: (card[:n], False)
        write = lambda self, b: written.append(b)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(Stream=Stream))
    turns = iter([True, False])
    live.run(is_enabled=lambda: False, keep_going=lambda: next(turns))
    assert opened["dtype"] == "int32" and opened["dither_off"] is True
    np.testing.assert_array_equal(written[0], card[:HOP])
    assert "60 ms cleaning, 30 ms passthrough" in capsys.readouterr().err
