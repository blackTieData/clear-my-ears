import numpy as np

from clear_my_ears import live
from clear_my_ears.engine import Engine


def test_pump_moves_audio_in_step(noisy):
    x = np.stack((noisy, noisy), axis=1)[: 480 * 40]
    blocks = iter([x[i : i + 480] for i in range(0, len(x), 480)])
    written = []
    states = iter([True] * 20 + [False] * 20)
    engine = Engine(2)
    hops = live.pump(lambda n: next(blocks, None), written.append, engine, lambda: next(states), lambda: True)
    assert hops == 40
    assert all(block.shape == (480, 2) for block in written)  # one block out per block in: no drift
    out = np.concatenate(written)
    # Once switched off, the output is exactly the delayed input.
    d = Engine.latency
    np.testing.assert_array_equal(out[480 * 22 :], x[480 * 22 - d : -d])
