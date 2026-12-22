"""Audio-loop path: sound card in, commentary removed, sound card out.

This is the hookup where the TV keeps the picture and only its audio output
(optical, ARC extractor or analogue) passes through the box on its way to the
speakers. Nothing here touches video, so the added delay is what matters: about
40 ms from the engine plus the sound card buffers.

Switched off, the loop is a passthrough: input samples are copied to the output
unchanged and skip the engine's delay, leaving one 10 ms block plus the sound card
buffers. Samples travel as 32-bit integers so that copy is exact for 16-, 24- and
32-bit sound cards.
"""

from __future__ import annotations

import sys
from typing import Callable, Sequence

import numpy as np

from .engine import Engine

HOP = 480  # the engine works in 10 ms hops; using the same block size adds no extra buffering
FULL_SCALE = 2.0**31


class Switcher:
    """Turns input blocks into output blocks, cleaned or passed through.

    The engine keeps running during passthrough so that switching back is immediate.
    The two paths differ in delay by `Engine.latency`, so a change skips (or repeats)
    that much sound; a crossfade across one block keeps it from clicking.
    """

    def __init__(self, engine: Engine, cleaning: bool = True):
        self._engine = engine
        self._cleaning = cleaning

    def process(self, block: np.ndarray, cleaning: bool) -> np.ndarray:
        """Take one int32 block of `HOP` frames, return one int32 block of the same shape."""
        cleaned = self._engine.process(block / FULL_SCALE)
        was, self._cleaning = self._cleaning, cleaning
        if not was and not cleaning:
            return block
        out = cleaned * FULL_SCALE  # float32: a power of two, so nothing is rounded here
        if was != cleaning:
            wet = np.linspace(float(was), float(cleaning), len(block), endpoint=False)[:, None]
            out = out * wet + block * (1 - wet)
        return np.clip(out.astype(np.float64), -FULL_SCALE, FULL_SCALE - 1).astype(np.int32)


def pump(read, write, engine: Engine, is_enabled: Callable[[], bool], keep_going: Callable[[], bool]) -> int:
    """Move audio from `read` to `write`, cleaned or passed through. Returns the hops processed."""
    switcher = Switcher(engine, is_enabled())
    hops = 0
    while keep_going():
        block = read(HOP)
        if block is None:
            break
        write(switcher.process(block, is_enabled()))
        hops += 1
    return hops


def _sounddevice():
    try:
        import sounddevice
    except ImportError:
        raise SystemExit('live audio needs the "live" extra: pip install "clear-my-ears[live]"') from None
    except OSError:
        raise SystemExit("live audio needs PortAudio: sudo apt install libportaudio2") from None
    return sounddevice


def run(
    input_device=None,
    output_device=None,
    channels: int = 2,
    channel_names: Sequence[str] | None = None,
    buffer: str | float = "high",
    is_enabled: Callable[[], bool] = lambda: True,
    keep_going: Callable[[], bool] = lambda: True,
    **engine_options,
) -> None:
    sd = _sounddevice()
    engine = Engine(channels, channel_names, **engine_options)
    glitches = 0

    with sd.Stream(
        samplerate=engine.sample_rate,
        blocksize=HOP,
        device=(input_device, output_device),
        channels=channels,
        dtype="int32",
        latency=buffer,
        dither_off=True,  # dither would alter the samples in passthrough
    ) as stream:
        card_in, card_out = stream.latency
        passthrough = card_in + card_out + HOP / engine.sample_rate
        cleaning = passthrough + engine.latency / engine.sample_rate
        print(
            f"running: {channels} ch, buses {engine.buses}, "
            f"delay about {cleaning * 1000:.0f} ms cleaning, {passthrough * 1000:.0f} ms passthrough "
            f"(sound card {1000 * (card_in + card_out):.0f} ms)",
            file=sys.stderr,
        )

        def read(n):
            nonlocal glitches
            block, overflowed = stream.read(n)
            glitches += bool(overflowed)
            return block

        def write(block):
            nonlocal glitches
            glitches += bool(stream.write(block))

        try:
            pump(read, write, engine, is_enabled, keep_going)
        except KeyboardInterrupt:
            pass
    if glitches:
        print(f"{glitches} buffer overruns/underruns; try --buffer with a larger value in seconds", file=sys.stderr)


def list_devices() -> str:
    return str(_sounddevice().query_devices())
