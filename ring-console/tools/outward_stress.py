"""Paired R3 center jitter. Repeats are not extra matches. Private replay required."""
import numpy as np

if __package__:
    from . import outward_probe
else:
    import outward_probe
from replay import combined_field, side_rank, transfer_field, transfer_check
from replay.recent_heading import score


def stress(key, split, rng):
    rows = transfer_check.inputs(key, 3, split)
    pairs = np.array([pair for _, pair, _ in rows], float)
    actual = np.array([circle for _, _, circle in rows], float)
    repeats = np.tile(pairs, (6, 1, 1, 1))
    repeats[1:, :, :, :2] += rng.uniform(-2, 2, size=(5, len(rows), 2, 2))
    x = repeats.reshape(-1, 2, 3)
    bank = np.vstack(transfer_field.banks(key, split))
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
    final = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
    y = np.tile(actual, (6, 1))
    return np.column_stack([score(z, y), score(final, y)]).reshape(6, len(rows), 2)


if __name__ == "__main__":
    rng = np.random.default_rng(427)
    for splits in (("S31S1", "S31S2"), ("gameplay",)):
        data = np.concatenate([stress(k, s, rng) for k in ("WE", "SP") for s in splits], axis=1)
        means = data.mean(1)*100
        print(splits, data.shape[1], "clean", means[0].round(3),
              "jittered", means[1:].mean(0).round(3),
              "paired deltas pp", np.diff(means[1:], axis=1).ravel().round(3))
