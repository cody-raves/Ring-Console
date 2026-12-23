"""Offline R3 replay: maximize expected IoU over a multimodal destination field."""
import numpy as np


def lattice():
    angle = np.arange(72) * np.pi / 36
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    return np.vstack([np.zeros((1, 2)), *(r * direction for r in (.25, .5, .75, .9, 1.))])


def overlap(a, b, radius):
    """IoU of equal-radius discs for every candidate and latent center."""
    u = np.minimum(1., np.linalg.norm(a[:, None] - b, axis=-1) / (2 * radius))
    area = np.arccos(u) - u * np.sqrt(1 - u*u)
    return area / (np.pi - area)


def predict(bank, pairs, reference):
    """Use only past R2/R3 circles, observed pairs and the reference calls."""
    grid = lattice()
    travel = np.linalg.norm(bank[:, 2, :2] - bank[:, 1, :2], axis=1)
    ratios = travel / (bank[:, 1, 2] - bank[:, 2, 2])
    levels, ids = np.unique(np.round(np.linalg.norm(grid, axis=1), 4), return_inverse=True)
    counts = np.bincount(np.argmin(abs(ratios[:, None] - levels), axis=1), minlength=len(levels))
    prior = (counts / np.bincount(ids))[ids]
    result = np.array(reference, dtype=float, copy=True)
    for pair, call in zip(pairs, result, strict=True):
        origin = pair[1, :2]
        gap = pair[1, 2] - call[2]
        sites = origin + gap * grid
        # Multiple historical destinations can support each site, even when
        # their parents lie on opposite sides of the proposed R3.
        parent = np.linalg.norm(bank[:, 1, :2] - origin, axis=1)
        dest = np.linalg.norm(sites[:, None] - bank[:, 2, :2], axis=-1)
        density = np.exp(-.5 * (dest / (.35 * gap))**2) @ np.exp(-.5 * (parent / (1.5 * gap))**2)
        distance = np.linalg.norm(sites - call[:2], axis=1)
        mass = prior * density * np.exp(-.5 * (distance / (.65 * gap))**2)
        candidates = np.vstack((call[:2], sites))
        call[:2] = candidates[np.argmax(overlap(candidates, sites, call[2]) @ mass)]
    return result


def evaluate(key, split):
    from replay import combined_field, recent_heading, side_rank, transfer_check, transfer_field

    rows = transfer_check.inputs(key, 3, split)
    pairs = np.array([pair for _, pair, _ in rows], float)
    bank = np.vstack(transfer_field.banks(key, split))
    ref = combined_field.predict(key, 3, pairs, split)
    if key == "SP":
        ref = side_rank.predict(pairs, ref, split)
    revised = predict(bank, pairs, ref)
    truth = np.array([answer for _, _, answer in rows], float)
    return np.column_stack([recent_heading.score(calls, truth) for calls in (ref, revised)])


def report(label, scores):
    a, b = scores.T
    print(label, len(a), f"{a.mean():.3%} -> {b.mean():.3%}", "wins/losses",
          sum(b > a), sum(b < a), ">=80", sum(a >= .8), sum(b >= .8),
          "<30", sum(a < .3), sum(b < .3))


def main():
    groups = {"S31": [], "gameplay": []}
    for key in ("WE", "SP"):
        for split in ("S31S1", "S31S2", "gameplay"):
            scores = evaluate(key, split)
            report(key + " " + split, scores)
            groups[split[:3] if split.startswith("S31") else split].append(scores)
    for name, results in groups.items():
        report(name, np.vstack(results))
    report("All", np.vstack(groups["S31"] + groups["gameplay"]))


if __name__ == "__main__":
    main()
