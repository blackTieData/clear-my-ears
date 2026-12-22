"""Even out what is left after the announcer is subtracted.

The speech estimate changes a lot from one 10 ms frame to the next. Subtracting it
as it is ducks the crowd under every syllable and lets it snap back between them,
and lets the odd consonant through on its own. Both are heard as small thumps.

`Smoother` works per frequency band, only where speech is being removed or was a
moment ago: gaps are filled with noise at the level the crowd had just before, and
short bursts above the surrounding level are softened. It uses no future frames, so
it adds no delay, and where no speech is being removed it changes nothing.
"""

from __future__ import annotations

import numpy as np

HOP_S = 0.01
SETTLE = 3  # frames without speech before a band is used to learn the crowd's level


def _per_hop(seconds: float) -> float:
    """Smoothing factor for a time constant."""
    return float(np.exp(-HOP_S / seconds))


class Smoother:
    def __init__(
        self,
        band_start: np.ndarray,
        band_size: np.ndarray,
        release_s: float = 0.15,  # how long the smoothing lingers after speech stops
        fill_db: float = 0.0,  # gaps are filled up to this level relative to the crowd
        burst_db: float = 3.0,  # bursts are softened from this level above their surroundings
        burst_slope: float = 0.3,  # dB let through per dB above that (1 = no softening)
    ):
        self._start = band_start
        self._size = band_size
        self._band_of_bin = np.repeat(np.arange(len(band_size)), band_size.astype(int))
        self._release = _per_hop(release_s)
        self._fill = 10 ** (fill_db / 10)
        self._burst = 10 ** (burst_db / 10)
        self._burst_exponent = (1 - burst_slope) / 2  # power ratio to amplitude gain
        self._up, self._down = _per_hop(0.7), _per_hop(0.2)
        self._level_mem, self._gap_mem = _per_hop(0.15), _per_hop(0.02)
        self._rng = np.random.default_rng(0)
        bands = len(band_size)
        self._active = np.zeros(bands)  # 0 = no speech being removed here, 1 = fully
        self._crowd = np.zeros(bands)  # power while no speech is being removed
        self._heard = np.zeros(bands)  # frames that went into `_crowd`
        self._since = np.zeros(bands)  # frames since speech was last removed
        self._level = np.zeros(bands)  # power of what is left, recent average
        self._gap = np.zeros(bands)  # the same, much shorter average

    def _power(self, spec: np.ndarray) -> np.ndarray:
        return np.add.reduceat(spec.real.astype(float) ** 2 + spec.imag.astype(float) ** 2, self._start) / self._size

    def __call__(self, mix: np.ndarray, speech: np.ndarray) -> np.ndarray:
        """Return the spectrum to subtract from `mix` in place of `speech`."""
        rest = mix - speech
        p_mix, p_rest = self._power(mix), self._power(rest)
        removed_db = 10 * np.log10((p_mix + 1e-12) / (p_rest + 1e-12))
        active = np.maximum(np.clip((removed_db - 1) / 5, 0, 1), self._active * self._release)
        active[active < 0.05] = 0
        self._active = active

        # Learn the crowd's level between words. It follows a drop faster than a rise,
        # so a cut to a quiet studio does not keep the stadium's level for long.
        self._since = np.where(removed_db < 1, self._since + 1, 0)
        learn = self._since > SETTLE
        memory = np.where(p_rest > self._crowd, self._up, self._down)
        memory = np.minimum(memory, self._heard / (self._heard + 1))
        self._crowd = np.where(learn, self._crowd * memory + p_rest * (1 - memory), self._crowd)
        self._heard += learn
        known = self._heard >= 20

        # The surroundings a burst is compared with exclude the frame itself.
        ceiling = self._burst * np.maximum(self._level, self._crowd)
        self._level = self._level * self._level_mem + p_rest * (1 - self._level_mem)
        self._gap = self._gap * self._gap_mem + p_rest * (1 - self._gap_mem)
        idle = active == 0
        if idle.all():
            return speech

        gain = np.ones_like(p_rest)
        over = known & (p_rest > ceiling)
        gain[over] = (ceiling[over] / p_rest[over]) ** (self._burst_exponent * active[over])
        missing = np.minimum(self._crowd * self._fill, p_mix) - np.minimum(self._gap, p_rest)
        fill = np.sqrt(np.where(known, np.maximum(missing, 0) * active, 0) / 2)

        shaped = rest * gain[self._band_of_bin]
        noise = self._rng.standard_normal((2, len(mix)))
        shaped = shaped + (noise[0] + 1j * noise[1]) * fill[self._band_of_bin]
        return np.where(idle[self._band_of_bin], speech, mix - shaped)
