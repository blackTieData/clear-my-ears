"""Audio/video path: copy the video untouched, strip the commentary, rejoin in sync.

Works on anything FFmpeg can open: files, network streams (HLS, RTSP, UDP/SRT
transport streams, ...) and pipes. Video packets are passed through without being
decoded. Audio is decoded, cleaned by the engine and re-encoded. The engine's
delay is removed again by dropping its first `latency` output samples, so the
cleaned audio carries the same timestamps as the original and stays lip-synced.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import av
import numpy as np

from .engine import Engine

RATE = Engine.sample_rate


@dataclass
class Summary:
    media_seconds: float
    wall_seconds: float
    channels: int
    buses: list


# What FFmpeg assumes when a source (WAV, raw PCM, capture cards) does not say
# which speaker each channel belongs to.
ASSUMED_LAYOUTS = {1: "mono", 2: "stereo", 3: "2.1", 4: "4.0", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}


def _layout(codec_context) -> av.AudioLayout:
    layout = codec_context.layout
    if all(c.name != "NONE" for c in layout.channels):
        return layout
    count = codec_context.channels
    if count not in ASSUMED_LAYOUTS:
        raise ValueError(f"cannot tell what the {count} audio channels are")
    return av.AudioLayout(ASSUMED_LAYOUTS[count])


def _bit_rate(codec: str, channels: int) -> int | None:
    if codec.startswith("pcm") or codec == "flac":
        return None
    return min(96_000 * channels, 640_000)


def run(
    src,
    dst,
    *,
    input_format: str | None = None,
    input_options: dict | None = None,
    output_format: str | None = None,
    audio_codec: str = "aac",
    audio_index: int = 0,
    is_enabled: Callable[[], bool] = lambda: True,
    **engine_options,
) -> Summary:
    """Read `src`, write `dst` with the commentary removed.

    Both may be paths, URLs, open binary files, or "-" for stdin / stdout.
    """
    in_file = sys.stdin.buffer if src == "-" else src
    out_file = sys.stdout.buffer if dst == "-" else dst
    if not isinstance(out_file, str) and output_format is None:
        output_format = "matroska"

    started = time.monotonic()
    with av.open(in_file, format=input_format, options=input_options or {}) as inp, av.open(
        out_file, "w", format=output_format
    ) as out:
        if not inp.streams.audio:
            raise ValueError("input has no audio stream")
        a_in = inp.streams.audio[audio_index]
        layout = _layout(a_in.codec_context)
        names = [c.name for c in layout.channels]
        engine = Engine(len(names), names, **engine_options)

        copies = {v.index: out.add_stream_from_template(v, opaque=True) for v in inp.streams.video}
        a_out = out.add_stream(audio_codec, rate=RATE, layout=layout.name)
        if (bit_rate := _bit_rate(audio_codec, len(names))) is not None:
            a_out.codec_context.bit_rate = bit_rate

        resampler = av.AudioResampler(format="fltp", layout=layout, rate=RATE)
        skip = engine.latency  # engine delay still to be dropped
        first_pts: int | None = None  # timestamp of the first audio sample, in samples
        written = 0

        def emit(samples: np.ndarray) -> None:
            nonlocal skip, written
            if skip:
                drop = min(skip, len(samples))
                samples, skip = samples[drop:], skip - drop
            if not len(samples):
                return
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples.T), format="fltp", layout=layout.name)
            frame.sample_rate = RATE
            frame.time_base = Fraction(1, RATE)
            frame.pts = first_pts + written
            written += len(samples)
            out.mux(a_out.encode(frame))

        def feed(frames) -> None:
            nonlocal first_pts
            for frame in frames:
                if first_pts is None:
                    first_pts = round((frame.pts or 0) * frame.time_base * RATE)
                engine.enabled = is_enabled()
                emit(engine.process(frame.to_ndarray().T))

        for packet in inp.demux(list(inp.streams.video) + [a_in]):
            if packet.stream.index in copies:
                if not packet.size:
                    continue  # demuxer flush marker
                packet.stream = copies[packet.stream.index]
                out.mux(packet)
            else:
                for decoded in packet.decode():  # an empty packet flushes the decoder
                    feed(resampler.resample(decoded))
        feed(resampler.resample(None))
        if first_pts is not None:
            emit(engine.flush())
        out.mux(a_out.encode(None))

    return Summary(written / RATE, time.monotonic() - started, len(names), engine.buses)
