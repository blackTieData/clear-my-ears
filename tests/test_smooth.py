import numpy as np
import pytest

from clear_my_ears import dfn
from clear_my_ears.smooth import Smoother

WIDTHS = dfn.erb_widths()
STARTS = np.concatenate(([0], np.cumsum(WIDTHS)[:-1]))


@pytest.fixture
def smoother():
    return Smoother(STARTS, WIDTHS.astype(np.float32))


def crowd_frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, dfn.BINS)) + 1j * rng.standard_normal((n, dfn.BINS))) * 0.01


def db(frames):
    return 10 * np.log10(np.mean(np.abs(frames) ** 2))


def test_changes_nothing_when_no_speech_is_removed(smoother):
    silence = np.zeros(dfn.BINS, dtype=np.complex64)
    frames = crowd_frames(100)
    frames[50] *= 20  # a loud hit
    for frame in frames:
        np.testing.assert_array_equal(smoother(frame, silence), silence)


def test_fills_the_gap_left_by_a_word_and_then_lets_go(smoother):
    crowd = crowd_frames(200)
    voice = crowd_frames(200, seed=1) * 10
    voice[:100] = voice[130:] = 0
    mix = crowd + voice
    # The worst case: the estimate takes the crowd away together with the voice.
    estimate = np.where(voice != 0, mix, 0)
    left = np.array([m - smoother(m, e) for m, e in zip(mix, estimate)])
    assert abs(db(left[100:130]) - db(crowd)) < 1
    np.testing.assert_array_equal(left[180:], mix[180:])


def test_softens_a_burst_between_words(smoother):
    crowd = crowd_frames(130)
    voice = crowd_frames(130, seed=1) * 10
    voice[:100] = 0
    voice[115] = 0
    crowd[115] *= 6  # a consonant the model missed: 16 dB above the crowd
    left = np.array([c + v - smoother(c + v, v) for c, v in zip(crowd, voice)])
    assert 2 < db(left[115]) - db(crowd[:100]) < 11


def test_background_is_steadier_than_with_plain_subtraction(speech, crowd):
    mix = speech + crowd

    def cleaned(smooth):
        return mix[: -dfn.DELAY] - dfn.SpeechEstimator(smooth=smooth).process(mix)[dfn.DELAY :]

    def unevenness(out):
        voiced = np.abs(np.lib.stride_tricks.sliding_window_view(speech[: len(out)], 480)[::480]).max(1) > 0.02
        spec = np.abs(np.fft.rfft(out[: len(out) // 480 * 480].reshape(-1, 480) * np.hanning(480))) ** 2
        level = 10 * np.log10(np.stack([b.mean(1) for b in np.array_split(spec[:, 4:80], 6, axis=1)], 1) + 1e-12)
        return np.abs(np.diff(level, axis=0))[voiced[1:]].mean()

    # The crowd is uneven by itself; what counts is how much the removal adds to that.
    natural = unevenness(crowd[: -dfn.DELAY])
    assert unevenness(cleaned(True)) - natural < (unevenness(cleaned(False)) - natural) / 2
