import os

import numpy as np

from clear_my_ears import desktop

BLOCK = desktop.BLOCK_BYTES


def block(value):
    return np.full((desktop.HOP, desktop.CHANNELS), value, np.int32)


def test_writer_copies_exactly_then_blends_when_the_queue_builds_up():
    r, w = os.pipe()
    with os.fdopen(r, "rb", buffering=0) as out, os.fdopen(w, "wb", buffering=0) as pipe:
        writer = desktop.Writer(pipe, latency_ms=30)
        for i in range(8):  # one more than the limit of 7
            writer(block(i))
        assert out.read(BLOCK * 8) == b"".join(block(i).tobytes() for i in range(8))
        for _ in range(8):
            writer(block(0))
        writer(block(0))  # queue is over the limit: held back
        writer(block(1000))  # blended with the held one
        assert writer.blended == 1
        got = np.frombuffer(out.read(BLOCK * 20), np.int32).reshape(-1, 2)
        assert len(got) == 9 * desktop.HOP  # ten blocks in, nine out
        assert got[-desktop.HOP, 0] == 0 and 990 < got[-1, 0] < 1000


LISTS = {
    ("list", "short", "sinks"): "46\thdmi\tm\ts\tRUNNING\n50\tclear_my_ears\tm\ts\tRUNNING",
    ("list", "sink-inputs"): 'Sink Input #7\n\tSink: 46\n\t\tapplication.process.id = "11"\n'
    'Sink Input #9\n\tSink: 50\n\t\tapplication.process.id = "22"\n',
}


def test_finds_where_our_stream_plays(monkeypatch):
    monkeypatch.setattr(desktop, "_pactl", lambda *a: LISTS[a])
    assert desktop.outputs() == ["hdmi"]
    assert desktop._playing_to(11) == ("7", "hdmi")
    assert desktop._playing_to(22) == ("9", "clear_my_ears")
    assert desktop._playing_to(33) is None


def test_watch_moves_a_looping_stream_back_and_stops_it_when_it_cannot(monkeypatch):
    from types import SimpleNamespace

    calls, killed = [], []
    play = SimpleNamespace(pid=22, kill=lambda: killed.append(True))

    def pactl(*a):
        if a[0] == "move-sink-input":
            calls.append(a)
            if len(calls) > 1:
                raise SystemExit("no such entity")
        return LISTS.get(a, "")

    monkeypatch.setattr(desktop, "_pactl", pactl)
    stop = SimpleNamespace(wait=lambda t: False)
    desktop._watch(play, "hdmi", stop)
    assert calls[0] == ("move-sink-input", "9", "hdmi")
    assert killed == [True]
