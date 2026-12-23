"""Withhold close historical inputs before predicting each S31 or gameplay R3."""
from unittest.mock import patch
import numpy as np
from replay import forward_data, transfer_check, transfer_field, combined_field, side_rank
from replay.recent_heading import norm, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def predict(key, split, x, banks):
    with patch.object(transfer_field, "banks", return_value=banks):
        z = combined_field.predict(key, 3, x, split)
        if key == "SP":
            z = side_rank.predict(x, z, split)
    bank = np.vstack(banks)
    return outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))


def check(key, split):
    cases = transfer_check.inputs(key, 3, split)
    x = np.asarray([p for _, p, _ in cases])
    y = np.asarray([a for _, _, a in cases])
    banks = transfer_field.banks(key, split)
    z = predict(key, split, x, banks)
    result = [score(z, y)]
    distances = [norm(x[:, None, :, :2]-b[None, :, :2, :2]).max(2) for b in banks]
    for limit in (4, 10, 20):
        changed = z.copy()
        affected = np.flatnonzero(np.hstack(distances).min(1) <= limit)
        for i in affected:
            subset = tuple(b[d[i] > limit] for b, d in zip(banks, distances, strict=True))
            changed[i] = predict(key, split, x[i:i+1], subset)[0]
        result.extend([score(changed, y), np.isin(np.arange(len(x)), affected)])
    return np.column_stack(result)


if __name__ == "__main__":
    for key in ("WE", "SP"):
        b = forward_data.full(key)[0][:, :, :2]
        d = norm(b[:, None]-b[None]).max(2)
        print(key, "closest full path", d[np.triu_indices(len(b), 1)].min())
    for splits in (("S31S1", "S31S2"), ("gameplay",)):
        pooled = []
        for key in ("WE", "SP"):
            a = np.vstack([check(key, s) for s in splits])
            pooled.append(a)
            print(key, splits, len(a), a.mean(0)*100)
        a = np.vstack(pooled)
        print("combined", len(a), a.mean(0)*100, a.sum(0)[2::2], (a>=.8).sum(0))
