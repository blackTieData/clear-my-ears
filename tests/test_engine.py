import numpy as np
import pytest

from clear_my_ears.engine import Engine, plan_buses

D = Engine.latency


def run(engine, x):
    return np.concatenate((engine.process(x), engine.flush()))[D:]


def split(out, speech, ambience):
    """Least-squares gains (dB) of the speech and ambience components left in `out`."""
    coef, *_ = np.linalg.lstsq(np.stack((speech, ambience), axis=1), out, rcond=None)
    return 20 * np.log10(np.abs(coef) + 1e-12)


@pytest.mark.parametrize(
    "names, options, expected",
    [
        (["FC"], {}, [(0,)]),
        (["FL", "FR"], {}, [(0, 1)]),
        (["FL", "FR"], {"dual": True}, [(0,), (1,)]),
        (["FL", "FR", "FC", "LFE", "BL", "BR"], {}, [(2,)]),
        (["FL", "FR", "FC", "LFE", "BL", "BR"], {"front": True}, [(2,), (0, 1)]),
        (["FL", "FR", "BL", "BR", "FC", "LFE"], {}, [(4,)]),
        (["FL", "FR", "LFE", "BL", "BR"], {}, [(0, 1)]),
    ],
)
def test_bus_planning(names, options, expected):
    assert plan_buses(names, **options) == expected


def test_switched_off_is_a_pure_delay(noisy):
    x = np.stack((noisy, noisy[::-1]), axis=1)[: 480 * 100]
    engine = Engine(2)
    engine.enabled = False
    np.testing.assert_array_equal(run(engine, x), x)


def test_output_does_not_depend_on_block_size(noisy):
    x = noisy[: 480 * 150, None]
    whole = run(Engine(1), x)
    engine, rng, pieces, i = Engine(1), np.random.default_rng(1), [], 0
    while i < len(x):
        n = int(rng.integers(1, 2000))
        pieces.append(engine.process(x[i : i + n]))
        i += n
    pieces.append(engine.flush())
    np.testing.assert_allclose(np.concatenate(pieces)[D:], whole, atol=1e-6)


def test_removes_commentary_and_keeps_the_crowd(speech, crowd):
    out = run(Engine(1), (speech + crowd)[:, None])[:, 0]
    speech_db, crowd_db = split(out, speech, crowd)
    assert speech_db < -20  # announcer down by more than 20 dB
    assert crowd_db > -4  # crowd level essentially kept


def test_stereo_keeps_the_stereo_image(speech, crowd):
    # Announcer in the middle, different crowd in each ear.
    left, right = speech + crowd, speech + crowd[::-1]
    x = np.stack((left, right), axis=1)
    out = run(Engine(2), x)
    np.testing.assert_allclose(out[:, 0] - out[:, 1], left - right, atol=1e-5)
    assert split(out[:, 0], speech, crowd)[0] < -20


def test_surround_only_touches_the_centre(speech, crowd):
    n = 480 * 300
    x = np.zeros((n, 6), dtype=np.float32)
    x[:, 0], x[:, 1] = crowd[:n], crowd[::-1][:n]
    x[:, 2] = speech[:n] + 0.5 * crowd[:n]
    x[:, 4], x[:, 5] = crowd[:n] * 0.7, crowd[::-1][:n] * 0.7
    out = run(Engine(6), x)
    np.testing.assert_array_equal(out[:, [0, 1, 3, 4, 5]], x[:, [0, 1, 3, 4, 5]])
    assert split(out[:, 2], speech[:n], 0.5 * crowd[:n])[0] < -20


def test_switching_is_click_free(speech, crowd):
    x = (speech + crowd)[: 480 * 200, None]
    engine, out = Engine(1), []
    for i in range(0, len(x), 480):
        engine.enabled = (i // 480 // 25) % 2 == 0  # flip every quarter second
        out.append(engine.process(x[i : i + 480]))
    out = np.concatenate(out)[:, 0]
    # No sample-to-sample jump larger than the input itself ever makes.
    assert np.abs(np.diff(out)).max() <= np.abs(np.diff(x[:, 0])).max() * 1.5
