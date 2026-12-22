"""Streaming DeepFilterNet3 speech estimator (numpy + onnxruntime).

Feed it 10 ms hops of 48 kHz mono audio; it returns the model's estimate of the
speech in that signal, delayed by `DELAY` samples. The signal processing around the
network (windowing, band features, normalization, deep filtering) follows the
reference implementation, restated for one frame per call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import model as _model
from .smooth import Smoother

SR = 48000
FFT = 960
HOP = 480
BINS = FFT // 2 + 1
NB_ERB = 32
NB_DF = 96
DF_ORDER = 5
LOOKAHEAD = 2  # frames the network looks into the future
DELAY = (FFT - HOP) + LOOKAHEAD * HOP  # output lags input by this many samples
NORM_ALPHA = 0.99  # exp(-hop / (sr * 1 s)), rounded as the reference does


def erb_widths(sr: int = SR, fft: int = FFT, nb_bands: int = NB_ERB, min_bins: int = 2) -> np.ndarray:
    """Number of FFT bins in each ERB band."""
    f32 = np.float32

    def freq2erb(f):
        return f32(9.265) * np.log1p(f32(f) / f32(24.7 * 9.265), dtype=f32)

    def erb2freq(e):
        return f32(24.7 * 9.265) * (np.exp(f32(e) / f32(9.265), dtype=f32) - f32(1))

    bin_hz = f32(sr) / f32(fft)
    low, high = freq2erb(0.0), freq2erb(sr / 2)
    step = (high - low) / f32(nb_bands)
    widths = np.zeros(nb_bands, dtype=np.int64)
    prev, over = 0, 0
    for i in range(1, nb_bands + 1):
        edge = int(np.round(erb2freq(low + f32(i) * step) / bin_hz))
        n = edge - prev - over
        if n < min_bins:
            over = min_bins - n
            n = min_bins
        else:
            over = 0
        widths[i - 1] = n
        prev = edge
    widths[-1] += 1  # fft/2 + 1 bins
    widths[-1] -= max(0, widths.sum() - (fft // 2 + 1))
    return widths


def vorbis_window(fft: int = FFT) -> np.ndarray:
    i = np.arange(fft, dtype=np.float64) + 0.5
    return np.sin(0.5 * np.pi * np.sin(0.5 * np.pi * i / (fft // 2)) ** 2).astype(np.float32)


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class SpeechEstimator:
    """Frame-by-frame speech estimate for one mono 48 kHz signal."""

    sample_rate = SR
    hop = HOP
    delay = DELAY

    def __init__(self, model_dir: Path | None = None, threads: int = 1, min_lsnr_db: float = -15.0, smooth: bool = False):
        model_dir = _model.ensure(model_dir)
        self._enc = _session(model_dir / "enc.onnx", threads)
        self._erb_dec = _session(model_dir / "erb_dec.onnx", threads)
        self._df_dec = _session(model_dir / "df_dec.onnx", threads)
        self._enc_out = [o.name for o in self._enc.get_outputs()]
        self._erb_out = [o.name for o in self._erb_dec.get_outputs()]
        self._df_out = [o.name for o in self._df_dec.get_outputs()]
        self._state_names = {
            id(s): [i.name for i in s.get_inputs() if i.name.startswith("h")]
            for s in (self._enc, self._erb_dec, self._df_dec)
        }
        self.min_lsnr_db = min_lsnr_db
        self._window = vorbis_window()
        widths = erb_widths()
        self._band_of_bin = np.repeat(np.arange(NB_ERB), widths)
        self._band_start = np.concatenate(([0], np.cumsum(widths)[:-1]))
        self._band_size = widths.astype(np.float32)
        self.smooth = smooth  # shape the estimate so that subtracting it leaves an even background
        self.lsnr_db = 0.0
        self.reset()

    def reset(self) -> None:
        self._analysis_mem = np.zeros(FFT - HOP, dtype=np.float32)
        self._synthesis_mem = np.zeros(FFT - HOP, dtype=np.float32)
        self._erb_mean = np.linspace(-60.0, -90.0, NB_ERB, dtype=np.float32)
        self._unit_norm = np.linspace(0.001, 0.0001, NB_DF, dtype=np.float32)
        # Histories, oldest first. Zero history matches the model's own zero padding.
        self._spec = np.zeros((DF_ORDER, BINS), dtype=np.complex64)
        self._feat_erb = np.zeros((1, 1, 3, NB_ERB), dtype=np.float32)
        self._feat_spec = np.zeros((1, 2, 3, NB_DF), dtype=np.float32)
        self._c0 = np.zeros((1, 64, DF_ORDER, NB_DF), dtype=np.float32)
        self._h = {
            key: {n: np.zeros((1, 1, 256), dtype=np.float32) for n in names}
            for key, names in self._state_names.items()
        }
        self._smoother = Smoother(self._band_start, self._band_size) if self.smooth else None
        self._frames = 0

    # -- signal processing ---------------------------------------------------

    def _analysis(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate((self._analysis_mem, x))
        self._analysis_mem = buf[HOP:].copy()
        return (np.fft.rfft(buf * self._window) / FFT).astype(np.complex64)

    def _synthesis(self, spec: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(spec, n=FFT).astype(np.float32) * FFT * self._window
        out = frame[:HOP] + self._synthesis_mem
        self._synthesis_mem = frame[HOP:].copy()
        return out

    def _features(self, spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        power = spec.real**2 + spec.imag**2
        erb = np.add.reduceat(power, self._band_start) / self._band_size
        erb = 10.0 * np.log10(erb + 1e-10)
        self._erb_mean = erb * (1 - NORM_ALPHA) + self._erb_mean * NORM_ALPHA
        feat_erb = (erb - self._erb_mean) / 40.0

        low = spec[:NB_DF]
        self._unit_norm = np.abs(low) * (1 - NORM_ALPHA) + self._unit_norm * NORM_ALPHA
        low = low / np.sqrt(self._unit_norm)
        return feat_erb.astype(np.float32), np.stack((low.real, low.imag)).astype(np.float32)

    def _run(self, session: ort.InferenceSession, outputs: list[str], feeds: dict) -> dict:
        states = self._h[id(session)]
        feeds.update(states)
        result = dict(zip(outputs, session.run(outputs, feeds)))
        for name in states:
            states[name] = result[name.replace("_in", "_out")]
        return result

    # -- public ---------------------------------------------------------------

    def process_hop(self, x: np.ndarray) -> np.ndarray:
        """Take `HOP` new samples, return `HOP` samples of estimated speech (delayed by `DELAY`)."""
        spec = self._analysis(np.asarray(x, dtype=np.float32))
        feat_erb, feat_spec = self._features(spec)

        self._spec = np.roll(self._spec, -1, axis=0)
        self._spec[-1] = spec
        self._feat_erb = np.roll(self._feat_erb, -1, axis=2)
        self._feat_erb[0, 0, -1] = feat_erb
        self._feat_spec = np.roll(self._feat_spec, -1, axis=2)
        self._feat_spec[0, :, -1] = feat_spec

        enc = self._run(self._enc, self._enc_out, {"feat_erb": self._feat_erb, "feat_spec": self._feat_spec})
        self._c0 = np.roll(self._c0, -1, axis=2)
        self._c0[:, :, -1] = enc["c0"][:, :, 0]
        mask = self._run(
            self._erb_dec,
            self._erb_out,
            {"emb": enc["emb"], "e3": enc["e3"], "e2": enc["e2"], "e1": enc["e1"], "e0": enc["e0"]},
        )["m"]
        coefs = self._run(self._df_dec, self._df_out, {"emb": enc["emb"], "c0": self._c0})["coefs"]

        self._frames += 1
        self.lsnr_db = float(enc["lsnr"].reshape(-1)[0])
        # The frame being produced sits in the middle of the history: two frames of
        # past and two of future context on either side.
        target = self._spec[DF_ORDER - 1 - LOOKAHEAD]
        if self._frames <= LOOKAHEAD or self.lsnr_db < self.min_lsnr_db:
            # Nothing to say yet, or the model sees no speech in this frame.
            speech = np.zeros(BINS, dtype=np.complex64)
        else:
            speech = target * mask.reshape(NB_ERB)[self._band_of_bin]
            c = coefs.reshape(NB_DF, DF_ORDER, 2)
            c = c[..., 0] + 1j * c[..., 1]
            speech[:NB_DF] = np.einsum("kf,fk->f", self._spec[:, :NB_DF], c)
        if self._smoother:
            speech = self._smoother(target, speech)
        return self._synthesis(speech.astype(np.complex64))

    def process(self, x: np.ndarray) -> np.ndarray:
        """Convenience for whole signals: length must be a multiple of `HOP`."""
        x = np.asarray(x, dtype=np.float32)
        out = np.empty_like(x)
        for i in range(0, len(x), HOP):
            out[i : i + HOP] = self.process_hop(x[i : i + HOP])
        return out
