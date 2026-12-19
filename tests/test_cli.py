import os
import signal
import sys

import av

from clear_my_ears import cli


def test_signal_toggles_removal():
    switch = cli.Switch(True)
    os.kill(os.getpid(), signal.SIGUSR1)
    assert switch() is False
    os.kill(os.getpid(), signal.SIGUSR1)
    assert switch() is True


def test_play_feeds_the_player_a_complete_stream(assets, tmp_path, monkeypatch):
    """--play pipes Matroska into the player's stdin; a stand-in player saves what it gets."""
    received = tmp_path / "received.mkv"
    saver = "import sys, shutil; shutil.copyfileobj(sys.stdin.buffer, open(sys.argv[1], 'wb'))"
    monkeypatch.setattr(cli, "_player", lambda: [sys.executable, "-c", saver, str(received)])
    assert cli.main(["stream", str(assets["noisy.wav"]), "--play"]) == 0
    with av.open(str(received)) as c:
        samples = sum(f.samples for f in c.decode(audio=0))
    assert samples > 10 * 48000
