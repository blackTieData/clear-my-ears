"""Commentary removal engine: multichannel audio in, the same audio without the announcer out.

The engine is independent of where audio comes from. Callers push blocks of any
size and get back whatever is ready; the output is the input delayed by
`Engine.latency` samples with the commentary subtracted. Callers that also carry
video delay it by the same amount (or drop the first `latency` output samples and
keep the original timestamps) so picture and sound stay aligned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .dfn import DELAY, HOP, SR, SpeechEstimator

# Channel order used when the caller does not name the channels (WAV / SMPTE order).
DEFAULT_LAYOUTS = {
    1: ["FC"],
    2: ["FL", "FR"],
    3: ["FL", "FR", "FC"],
    6: ["FL", "FR", "FC", "LFE", "BL", "BR"],
    8: ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
}


def plan_buses(channel_names: Sequence[str], front: bool = False, dual: bool = False) -> list[tuple[int, ...]]:
    """Decide which channels carry the commentary.

    Each bus is a group of channels whose average is searched for speech; whatever
    is found is subtracted from every channel in the group.

    * A centre channel carries broadcast commentary, so surround sources only have
      the centre processed (`front=True` also treats the front pair, for broadcasts
      that bleed the announcer into left/right).
    * Stereo sources have the announcer panned to the middle, so the pair is
      processed as one bus: the stereo image of everything else is untouched.
      `dual=True` treats left and right separately, for off-centre commentary.
    """
    names = [n.upper() for n in channel_names]
    pair = ("FL" in names and "FR" in names) and (names.index("FL"), names.index("FR"))
    buses: list[tuple[int, ...]] = []
    if "FC" in names:
        buses.append((names.index("FC"),))
        if not (front and pair):
            return buses
    if pair:
        buses.extend([(pair[0],), (pair[1],)] if dual else [pair])
    if not buses:
        buses = [(0, 1)] if len(names) >= 2 else [(0,)]
    return buses


class Engine:
    sample_rate = SR
    latency = DELAY  # samples between a sound entering and leaving the engine

    def __init__(
        self,
        channels: int,
        channel_names: Sequence[str] | None = None,
        front: bool = False,
        dual: bool = False,
        model_dir: Path | None = None,
        threads: int = 1,
    ):
        if channel_names is None:
            channel_names = DEFAULT_LAYOUTS.get(channels) or [f"C{i}" for i in range(channels)]
        if len(channel_names) != channels:
            raise ValueError(f"{channels} channels but {len(channel_names)} channel names")
        self.channels = channels
        self.buses = plan_buses(channel_names, front=front, dual=dual)
        self._estimators = [SpeechEstimator(model_dir, threads=threads, smooth=True) for _ in self.buses]
        self._pending = np.zeros((0, channels), dtype=np.float32)
        self._history = np.zeros((DELAY, channels), dtype=np.float32)
        self._gain = 1.0  # how much of the commentary estimate is being removed right now
        self.enabled = True

    def _hop(self, x: np.ndarray) -> np.ndarray:
        self._history = np.concatenate((self._history, x))
        out = self._history[:HOP].copy()
        self._history = self._history[HOP:]
        # Ramp across one hop when switched on or off so the change does not click.
        target = 1.0 if self.enabled else 0.0
        ramp = np.linspace(self._gain, target, HOP, endpoint=False, dtype=np.float32)
        self._gain = target
        for bus, estimator in zip(self.buses, self._estimators):
            speech = estimator.process_hop(x[:, bus].mean(axis=1)) * ramp
            for ch in bus:
                out[:, ch] -= speech
        return out

    def process(self, block: np.ndarray) -> np.ndarray:
        """Push `block` (frames x channels, float32, 48 kHz); return the frames that are ready.

        Output comes in whole 10 ms hops, so the returned length can differ from the
        input length (and can be zero). Over time, output = input delayed by `latency`.
        """
        block = np.asarray(block, dtype=np.float32).reshape(-1, self.channels)
        self._pending = np.concatenate((self._pending, block))
        hops = len(self._pending) // HOP
        if not hops:
            return np.zeros((0, self.channels), dtype=np.float32)
        out = [self._hop(self._pending[i * HOP : (i + 1) * HOP]) for i in range(hops)]
        self._pending = self._pending[hops * HOP :]
        return np.concatenate(out)

    def flush(self) -> np.ndarray:
        """Push silence until everything already received has come out."""
        owed = len(self._pending) + DELAY
        pad = np.zeros((-(-owed // HOP) * HOP - len(self._pending), self.channels), dtype=np.float32)
        return self.process(pad)[:owed]
