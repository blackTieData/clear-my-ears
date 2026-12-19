import numpy as np

from clear_my_ears import dfn


def si_sdr(reference, estimate):
    scaled = reference * np.dot(reference, estimate) / np.dot(reference, reference)
    return 10 * np.log10(np.sum(scaled**2) / np.sum((estimate - scaled) ** 2))


def test_band_layout_covers_every_bin():
    widths = dfn.erb_widths()
    assert len(widths) == dfn.NB_ERB and widths.sum() == dfn.BINS and widths.min() >= 2


def test_analysis_then_synthesis_is_a_pure_delay(noisy):
    est = dfn.SpeechEstimator()
    x = noisy[: 480 * 50]
    y = np.concatenate([est._synthesis(est._analysis(x[i : i + 480])) for i in range(0, len(x), 480)])
    np.testing.assert_allclose(y[480:], x[:-480], atol=1e-5)


def test_recovers_speech_from_noise_at_the_documented_delay(noisy, speech):
    out = dfn.SpeechEstimator().process(noisy)
    d = dfn.DELAY
    before = si_sdr(speech, noisy)
    after = si_sdr(speech[:-d], out[d:])
    assert after > before + 10
    # One sample either side is clearly worse, so DELAY is exact.
    assert after > si_sdr(speech[: -(d + 1)], out[d + 1 :]) + 3
    assert after > si_sdr(speech[: -(d - 1)], out[d - 1 :]) + 3
