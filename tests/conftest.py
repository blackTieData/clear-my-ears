"""Shared fixtures. The speech model and two short reference clips are downloaded
once into tests/.cache; tests that need them are skipped when that is not possible."""

import os
import urllib.request
from pathlib import Path

import av
import numpy as np
import pytest

from clear_my_ears import model

CACHE = Path(__file__).parent / ".cache"
ASSET_BASE = "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/v0.5.6/"
ASSETS = {
    "model.tar.gz": "models/DeepFilterNet3_onnx.tar.gz",
    "noisy.wav": "assets/noisy_snr0.wav",  # speech in noise
    "speech.wav": "assets/clean_freesound_33711.wav",  # the same speech on its own
}


def read_audio(path) -> np.ndarray:
    """Decode a file's first audio stream to float32, shaped (frames, channels)."""
    with av.open(str(path)) as c:
        frames = [f.to_ndarray() for f in c.decode(audio=0)]
        planar = c.streams.audio[0].codec_context.format.is_planar
        channels = c.streams.audio[0].codec_context.channels
    data = np.concatenate(frames, axis=1)
    data = data.T if planar else data.reshape(-1, channels)
    if data.dtype.kind == "i":
        data = data / float(np.iinfo(data.dtype).max + 1)
    return data.astype(np.float32)


@pytest.fixture(scope="session")
def assets() -> dict:
    CACHE.mkdir(exist_ok=True)
    paths = {}
    for name, remote in ASSETS.items():
        path = CACHE / name
        if not path.exists():
            try:
                with urllib.request.urlopen(ASSET_BASE + remote, timeout=120) as r:
                    path.write_bytes(r.read())
            except OSError as e:
                pytest.skip(f"cannot download test asset {remote}: {e}")
        paths[name] = path
    return paths


@pytest.fixture(scope="session", autouse=True)
def model_home(assets):
    """Point the package at a test-local model directory, built from the cached archive."""
    home = CACHE / "home"
    os.environ["CLEAR_MY_EARS_HOME"] = str(home)
    if not (model.default_model_dir() / "enc.onnx").exists():
        model.install(source=assets["model.tar.gz"])
    return home


@pytest.fixture(scope="session")
def speech(assets) -> np.ndarray:
    x = read_audio(assets["speech.wav"])[:, 0]
    return x[: len(x) // 480 * 480]


@pytest.fixture(scope="session")
def noisy(assets) -> np.ndarray:
    x = read_audio(assets["noisy.wav"])[:, 0]
    return x[: len(x) // 480 * 480]


@pytest.fixture(scope="session")
def crowd(speech) -> np.ndarray:
    """Stand-in for a stadium: pink noise with slow swells, 10 dB below the speech."""
    n, sr = len(speech), 48000
    rng = np.random.default_rng(0)
    spec = np.fft.rfft(rng.standard_normal(n))
    spec[1:] /= np.sqrt(np.arange(1, len(spec)))
    x = np.fft.irfft(spec, n=n)
    t = np.arange(n) / sr
    x *= 1 + 0.5 * np.sin(2 * np.pi * 0.15 * t) + 0.3 * np.sin(2 * np.pi * 0.4 * t + 1)
    x *= np.sqrt(np.mean(speech**2) / np.mean(x**2)) * 10 ** (-10 / 20)
    return x.astype(np.float32)
