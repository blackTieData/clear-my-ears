"""Desktop path: act as the computer's sound output.

Creates a virtual output called "Clear My Ears" and makes it the default. Whatever
programs play goes there as ordinary decoded sound, is cleaned, and continues to the
real output (HDMI, for instance). Works with PipeWire and PulseAudio through the
`pactl`, `parec` and `pacat` tools. Video is not involved, so the added delay matters.
"""

from __future__ import annotations

import array
import fcntl
import os
import re
import shutil
import subprocess
import sys
import termios
import threading
from typing import Callable

import numpy as np

from .engine import Engine
from .live import HOP, pump

SINK = "clear_my_ears"
CHANNELS = 2
BLOCK_BYTES = HOP * CHANNELS * 4  # int32
SPARE_BLOCKS = 4  # queue allowed beyond the sound system's own chunk size
ENV = {**os.environ, "LC_ALL": "C"}  # pactl's output is translated otherwise


def _pactl(*args: str) -> str:
    try:
        return subprocess.run(["pactl", *args], check=True, capture_output=True, text=True, env=ENV).stdout.strip()
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"pactl {' '.join(args)}: {e.stderr.strip()}") from None


def outputs() -> list[str]:
    """Names of the real sound outputs."""
    names = [line.split("\t")[1] for line in _pactl("list", "short", "sinks").splitlines()]
    return [n for n in names if n != SINK]


def _remove_leftovers() -> None:
    for line in _pactl("list", "short", "modules").splitlines():
        if f"sink_name={SINK}" in line:
            _pactl("unload-module", line.split("\t")[0])


def _playing_to(pid: int) -> tuple[str, str] | None:
    """(stream number, output name) of the sound stream a process is playing, if any."""
    sinks = dict(line.split("\t")[:2] for line in _pactl("list", "short", "sinks").splitlines())
    for entry in _pactl("list", "sink-inputs").split("Sink Input #")[1:]:
        if f'application.process.id = "{pid}"' in entry:
            sink = re.search(r"^\s*Sink: (\d+)", entry, re.M)
            return entry.split()[0], sinks.get(sink[1], "") if sink else ""
    return None


def _watch(play: subprocess.Popen, output: str, stop: threading.Event) -> None:
    """Keep the cleaned sound going to the real output.

    If that output disappears (TV switched off), the sound system may move our stream to
    the default output, which is our own virtual one: a feedback loop. Move it back, or
    stop playing when that is not possible.
    """
    while True:
        try:
            now = _playing_to(play.pid)
            if now and now[1] != output:
                _pactl("move-sink-input", now[0], output)
        except SystemExit:
            play.kill()
            return
        if stop.wait(0.5):
            return


class Writer:
    """Writes blocks to a pipe, keeping the queue in it short.

    The virtual and the real output run on different clocks. When the queue builds up
    because the real one is slower, two blocks are blended into one to catch up.
    """

    def __init__(self, pipe, latency_ms: int = 30):
        self._pipe = pipe
        self._limit = (SPARE_BLOCKS + latency_ms // 10) * BLOCK_BYTES  # sound arrives in chunks of latency_ms
        self._held: np.ndarray | None = None
        self.blended = 0

    def _queued(self) -> int:
        n = array.array("i", [0])
        fcntl.ioctl(self._pipe, termios.FIONREAD, n)
        return n[0]

    def __call__(self, block: np.ndarray) -> None:
        if self._held is not None:
            fade = np.linspace(0, 1, len(block), endpoint=False)[:, None]
            block = (self._held * (1 - fade) + block * fade).astype(np.int32)
            self._held = None
            self.blended += 1
        elif self._queued() > self._limit:
            self._held = block
            return
        self._pipe.write(block.tobytes())


def run(
    output: str | None = None,
    latency_ms: int = 30,
    is_enabled: Callable[[], bool] = lambda: True,
    keep_going: Callable[[], bool] = lambda: True,
    **engine_options,
) -> None:
    for tool in ("pactl", "parec", "pacat"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} is missing: sudo apt install pulseaudio-utils")
    engine = Engine(CHANNELS, **engine_options)  # first, so a failure leaves the sound setup alone
    _remove_leftovers()
    previous = _pactl("get-default-sink")
    real = outputs()
    output = output or previous
    if output not in real:
        raise SystemExit(f"no sound output called {output!r}; available: {', '.join(real) or 'none'}")

    fmt = ["--raw", "--format=s32le", "--rate=48000", f"--channels={CHANNELS}", f"--latency-msec={latency_ms}"]
    module = _pactl(
        "load-module", "module-null-sink", f"sink_name={SINK}", "rate=48000", f"channels={CHANNELS}",
        "sink_properties=device.description=Clear-My-Ears",
    )  # fmt: skip
    record = play = writer = None
    stop = threading.Event()
    try:
        # Before pacat starts: PipeWire treats a request for the default output as "whatever
        # the default is", and would follow the change to our own virtual output.
        _pactl("set-default-sink", SINK)
        # Own process group: Ctrl-C reaches this program only, which then shuts them down.
        record = subprocess.Popen(
            ["parec", "-d", f"{SINK}.monitor", *fmt], stdout=subprocess.PIPE, start_new_session=True
        )
        play = subprocess.Popen(
            ["pacat", "-p", "-d", output, "--property=node.dont-reconnect=true", *fmt],
            stdin=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        threading.Thread(target=_watch, args=(play, output, stop), daemon=True).start()
        print(f"running: everything this computer plays is cleaned and sent to {output}", file=sys.stderr)

        def read(n):
            data = record.stdout.read(BLOCK_BYTES)
            return np.frombuffer(data, np.int32).reshape(-1, CHANNELS) if len(data) == BLOCK_BYTES else None

        writer = Writer(play.stdin, latency_ms)
        pump(read, writer, engine, is_enabled, keep_going)
        if keep_going():
            print("the sound system closed the connection", file=sys.stderr)
    except KeyboardInterrupt:
        pass
    except BrokenPipeError:
        print(f"lost the sound output {output}", file=sys.stderr)
    finally:
        stop.set()
        for proc in (record, play):
            if proc:
                proc.terminate()
                proc.wait()
        if writer and writer.blended:
            print(f"{writer.blended} timing corrections of 10 ms", file=sys.stderr)
        for undo in (("set-default-sink", previous), ("unload-module", module)):
            try:
                _pactl(*undo)
            except SystemExit as e:
                print(e, file=sys.stderr)
