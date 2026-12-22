"""Command line entry point."""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import sys

from . import model


class Switch:
    """On/off state, flipped by SIGUSR1 (e.g. `pkill -USR1 -x clear-my-ears`)."""

    def __init__(self, on: bool):
        self.on = on
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._flip)

    def _flip(self, *_):
        self.on = not self.on
        print(f"commentary removal {'on' if self.on else 'off'}", file=sys.stderr)

    def __call__(self) -> bool:
        return self.on


def _engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--off", action="store_true", help="start with removal switched off (SIGUSR1 toggles)")
    p.add_argument("--front", action="store_true", help="surround sources: also clean the front left/right pair")
    p.add_argument("--dual", action="store_true", help="stereo: clean left and right separately (off-center commentary)")
    p.add_argument("--threads", type=int, default=1, help="CPU threads per model instance (default 1)")


def _player() -> list[str]:
    if shutil.which("mpv"):
        return ["mpv", "--really-quiet", "--fs", "--cache=no", "-"]
    if shutil.which("ffplay"):
        return ["ffplay", "-loglevel", "error", "-fs", "-autoexit", "-"]
    raise SystemExit("--play needs mpv or ffplay installed")


def _stream(args) -> int:
    from . import media

    if not args.play and args.output is None:
        raise SystemExit("give -o OUTPUT or --play")
    options = dict(kv.split("=", 1) for kv in args.input_option)
    player = subprocess.Popen(_player(), stdin=subprocess.PIPE) if args.play else None
    try:
        summary = media.run(
            args.input,
            player.stdin if player else args.output,
            input_format=args.input_format,
            input_options=options,
            output_format=args.format,
            audio_codec=args.audio_codec,
            audio_index=args.audio_stream,
            is_enabled=Switch(not args.off),
            front=args.front,
            dual=args.dual,
            threads=args.threads,
        )
    except BrokenPipeError:
        return 0  # the player was closed
    finally:
        if player:
            try:
                player.stdin.close()
            except OSError:
                pass
            player.wait()
    speed = summary.media_seconds / max(summary.wall_seconds, 1e-9)
    print(
        f"{summary.media_seconds:.1f} s of audio, {summary.channels} ch, buses {summary.buses}, "
        f"{speed:.1f}x real time",
        file=sys.stderr,
    )
    return 0


def _live(args) -> int:
    from . import live

    def device(value):
        return int(value) if value is not None and value.isdigit() else value

    try:
        buffer = float(args.buffer)
    except ValueError:
        buffer = args.buffer
    live.run(
        device(args.input),
        device(args.output),
        channels=args.channels,
        channel_names=args.layout.split(",") if args.layout else None,
        buffer=buffer,
        is_enabled=Switch(not args.off),
        front=args.front,
        dual=args.dual,
        threads=args.threads,
    )
    return 0


def _desktop(args) -> int:
    from . import desktop

    if args.list:
        print("\n".join(desktop.outputs()))
        return 0
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a plain `kill` also restores the sound setup
    desktop.run(
        args.output,
        latency_ms=args.latency,
        is_enabled=Switch(not args.off),
        dual=args.dual,
        threads=args.threads,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="clear-my-ears", description="Remove sports commentary, keep the crowd.")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("stream", help="file, network stream or pipe: video passes through, audio is cleaned")
    s.add_argument("input", help='path, URL, or "-" for stdin')
    s.add_argument("-o", "--output", help='path, URL, or "-" for stdout')
    s.add_argument("--play", action="store_true", help="play the result full screen (mpv or ffplay)")
    s.add_argument("--format", help="output container (default: from the file name; matroska for pipes)")
    s.add_argument("--input-format", help="force the input format")
    s.add_argument("--input-option", action="append", default=[], metavar="KEY=VALUE", help="FFmpeg input option")
    s.add_argument("--audio-codec", default="aac", help="output audio codec (default aac; e.g. ac3, flac, pcm_s16le)")
    s.add_argument("--audio-stream", type=int, default=0, help="which audio stream to use (default 0)")
    _engine_args(s)
    s.set_defaults(func=_stream)

    l = sub.add_parser("live", help="sound card in, sound card out (TV audio loop); off = low-delay passthrough")
    l.add_argument("--input", help="capture device name or number (see `devices`)")
    l.add_argument("--output", help="playback device name or number")
    l.add_argument("--channels", type=int, default=2)
    l.add_argument("--layout", help="channel order, e.g. FL,FR,FC,LFE,BL,BR (default: WAV order for the count)")
    l.add_argument("--buffer", default="high", help='sound card buffering: "low", "high" or seconds (default high)')
    _engine_args(l)
    l.set_defaults(func=_live)

    k = sub.add_parser("desktop", help="clean everything this computer plays (browser, apps); off = low-delay passthrough")
    k.add_argument("--output", help="real sound output to send to (default: the current one; see --list)")
    k.add_argument("--list", action="store_true", help="list sound outputs and exit")
    k.add_argument("--latency", type=int, default=30, metavar="MS", help="buffering on each side (default 30)")
    _engine_args(k)
    k.set_defaults(func=_desktop)

    d = sub.add_parser("devices", help="list sound cards")
    d.set_defaults(func=lambda a: print(__import__("clear_my_ears.live", fromlist=["x"]).list_devices()) or 0)

    f = sub.add_parser("fetch-model", help="download and prepare the speech model (also happens on first run)")
    f.set_defaults(func=lambda a: print(model.install()) or 0)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
