"""Audio-loop path: sound card in, commentary removed, sound card out.

This is the hookup where the TV keeps the picture and only its audio output
(optical, ARC extractor or analogue) passes through the box on its way to the
speakers. Nothing here touches video, so the added delay is what matters: about
40 ms from the engine plus the sound card buffers.
"""

from __future__ import annotations

import sys
from typing import Callable, Sequence

from .engine import Engine

HOP = 480  # the engine works in 10 ms hops; using the same block size adds no extra buffering


def pump(read, write, engine: Engine, is_enabled: Callable[[], bool], keep_going: Callable[[], bool]) -> int:
    """Move audio from `read` to `write` through the engine. Returns the hops processed."""
    hops = 0
    while keep_going():
        block = read(HOP)
        if block is None:
            break
        engine.enabled = is_enabled()
        write(engine.process(block))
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
        dtype="float32",
        latency=buffer,
    ) as stream:
        card_in, card_out = stream.latency
        total = card_in + card_out + (engine.latency + HOP) / engine.sample_rate
        print(
            f"running: {channels} ch, buses {engine.buses}, "
            f"delay about {total * 1000:.0f} ms (sound card {1000 * (card_in + card_out):.0f} ms)",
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
