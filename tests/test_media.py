"""End-to-end checks of the audio/video path: video untouched, audio in sync."""

import hashlib
import shutil
import subprocess
import sys

import av
import numpy as np
import pytest

from clear_my_ears import cli, media
from clear_my_ears.engine import Engine

RATE = 48000


@pytest.fixture(scope="module")
def clip(assets, tmp_path_factory):
    """Ten seconds of H.264 video (with B-frames) and stereo AAC speech-in-noise."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    path = tmp_path_factory.mktemp("clip") / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=10"]
        + ["-i", str(assets["noisy.wav"]), "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2"]
        + ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-shortest", str(path)],
        check=True,
    )
    return path


def video_packets(path):
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        return [
            (float(p.pts * p.time_base), hashlib.sha1(bytes(p)).hexdigest())
            for p in c.demux(v)
            if p.size
        ]


def audio_timeline(path):
    """Decoded audio (frames x channels) and the time in seconds of its first sample."""
    with av.open(str(path)) as c:
        frames = list(c.decode(audio=0))
    resampler = av.AudioResampler(format="fltp", layout=frames[0].layout, rate=RATE)
    start = float(frames[0].pts * frames[0].time_base)
    data = np.concatenate([r.to_ndarray() for f in frames for r in resampler.resample(f)], axis=1).T
    return data, start


def lag(reference, signal, search=4800):
    """Samples by which `signal` trails `reference` (cross-correlation peak)."""
    n = min(len(reference), len(signal)) - 2 * search
    ref = reference[search : search + n]
    scores = [np.dot(ref, signal[search + k : search + k + n]) for k in range(-search, search + 1)]
    return int(np.argmax(scores)) - search


def test_video_is_copied_bit_for_bit(clip, tmp_path):
    out = tmp_path / "out.mp4"
    media.run(str(clip), str(out))
    assert video_packets(out) == video_packets(clip)


def test_switched_off_reproduces_the_original_audio_in_place(clip, tmp_path):
    out = tmp_path / "out.mov"
    media.run(str(clip), str(out), audio_codec="pcm_s16le", is_enabled=lambda: False)
    original, t0 = audio_timeline(clip)
    result, t1 = audio_timeline(out)
    assert t1 == pytest.approx(t0, abs=1 / RATE)
    n = min(len(original), len(result))
    assert n > 9.9 * RATE
    np.testing.assert_allclose(result[:n], original[:n], atol=2e-4)  # 16-bit rounding only


@pytest.mark.parametrize("name, codec", [("out.mp4", "aac"), ("out.mkv", "flac"), ("out.ts", "ac3")])
def test_cleaned_audio_keeps_its_place_against_the_video(clip, tmp_path, name, codec):
    out = tmp_path / name
    summary = media.run(str(clip), str(out), audio_codec=codec)
    assert summary.buses == [(0, 1)]

    original, t0 = audio_timeline(clip)
    engine = Engine(2)
    expected = np.concatenate((engine.process(original), engine.flush()))[Engine.latency :]
    result, t1 = audio_timeline(out)

    # Position of the audio relative to the first video frame, before and after.
    v0, v1 = video_packets(clip)[0][0], video_packets(out)[0][0]
    shift = round(((t1 - v1) - (t0 - v0)) * RATE) + lag(expected[:, 0], result[:, 0])
    assert abs(shift) <= 48  # within a millisecond

    # And it really is the cleaned signal, not the original.
    k = lag(expected[:, 0], result[:, 0])
    n = min(len(expected), len(result) - max(k, 0)) - abs(k)
    a, b = expected[abs(k) : n, 0], result[abs(k) + k : n + k, 0]
    assert np.corrcoef(a, b)[0, 1] > 0.9


@pytest.mark.parametrize("source, target", [("in.mkv", "out.mp4"), ("in.mkv", "out.ts"), ("in.ts", "out.mkv")])
def test_other_containers_keep_every_video_frame(clip, tmp_path, source, target):
    src, out = tmp_path / source, tmp_path / target
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-c", "copy", str(src)], check=True)
    media.run(str(src), str(out))
    before, after = video_packets(src), video_packets(out)
    assert len(after) == len(before) == 300
    # Same frames at the same spacing (containers may shift the whole timeline).
    offsets = [b[0] - a[0] for a, b in zip(sorted(before), sorted(after))]
    assert max(offsets) - min(offsets) < 0.002


def test_surround_source_has_only_its_center_cleaned(speech, crowd, tmp_path):
    """A 5.1 WAV without channel labels: announcer in the center, crowd everywhere else."""
    import wave

    n = 5 * RATE
    x = np.zeros((n, 6), dtype=np.float32)
    x[:, 0], x[:, 1], x[:, 4], x[:, 5] = crowd[:n], crowd[::-1][:n], crowd[:n] * 0.7, crowd[::-1][:n] * 0.7
    x[:, 2] = speech[:n] + 0.3 * crowd[:n]
    src, out = tmp_path / "in.wav", tmp_path / "out.mka"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(6)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    summary = media.run(str(src), str(out), audio_codec="flac")
    assert summary.buses == [(2,)]
    result, _ = audio_timeline(out)
    assert result.shape[1] == 6
    np.testing.assert_allclose(result[:n, [0, 1, 4, 5]], x[: len(result), [0, 1, 4, 5]], atol=2e-4)
    center_before, center_after = np.sqrt(np.mean(x[:, 2] ** 2)), np.sqrt(np.mean(result[:, 2] ** 2))
    assert 20 * np.log10(center_after / center_before) < -6  # the announcer dominated the center


def test_command_line_stream_to_file(clip, tmp_path):
    out = tmp_path / "cli.mkv"
    assert cli.main(["stream", str(clip), "-o", str(out)]) == 0
    assert len(video_packets(out)) == len(video_packets(clip))
    result, _ = audio_timeline(out)
    assert len(result) > 9.9 * RATE


def test_pipe_in_pipe_out(clip, tmp_path):
    """The capture-card recipe: a transport stream on stdin, Matroska on stdout."""
    ts = tmp_path / "in.ts"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-c", "copy", str(ts)], check=True)
    out = tmp_path / "piped.mkv"
    with open(ts, "rb") as src, open(out, "wb") as dst:
        subprocess.run(
            [sys.executable, "-m", "clear_my_ears.cli", "stream", "-", "-o", "-", "--audio-codec", "flac"],
            stdin=src,
            stdout=dst,
            check=True,
        )
    assert len(video_packets(out)) == len(video_packets(clip))
    result, _ = audio_timeline(out)
    assert len(result) > 9.9 * RATE


def test_video_without_a_matching_encoder_is_still_copied(tmp_path):
    """AV1 is decoded by libdav1d, a name no encoder has; copying must not need one."""
    src, out = tmp_path / "in.mkv", tmp_path / "out.mkv"
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2"]
        + ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2"]
        + ["-c:v", "libsvtav1", "-preset", "12", "-c:a", "flac", str(src)]
    )
    if made.returncode:
        pytest.skip("ffmpeg cannot encode AV1")
    media.run(str(src), str(out))
    assert len(video_packets(src)) == 60
    assert video_packets(out) == video_packets(src)
