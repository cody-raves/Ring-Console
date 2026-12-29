"""Locked Hybrid: original Storm Point first, then V2 endings or upgraded R3/R4."""
from math import isfinite

from . import locked_inputs, vision

MAPS = {"mp_rr_tropic_island_mu2": "SP", "mp_rr_desertlands_hu": "WE", "edistrict": "ED"}


def predict(pair, map_id, side):
    """The frozen routes only depend on the latest two measured rings."""
    if map_id not in MAPS:
        raise ValueError("Locked Hybrid supports Storm Point, World's Edge and E-District.")
    if (len(pair) != 2 or pair[0].number not in (1, 2, 3)
            or pair[1].number != pair[0].number + 1
            or not isfinite(side) or side <= 0 or not pair[0].radius > pair[1].radius > 0
            or any(not (0 <= c.x < side and 0 <= c.y < side and isfinite(c.radius)) for c in pair)):
        raise ValueError("Check the map and the two visible rings.")
    scale = 1355. / side
    observed = [vision.RingCircle(c.number, c.x*scale, c.y*scale, c.radius*scale) for c in pair]
    key = MAPS[map_id]
    parent = observed[-1]
    if key == "SP":
        from . import locked_pair
        model = "Hybrid2"
        x, y, radius = locked_pair.predict(key, observed)
    else:
        from . import locked_heat
        center = locked_inputs.meters(key, [parent.x, parent.y])
        native = locked_heat.predict(key, parent.number, center)
        if parent.number == 4:
            if not native["spots"]:
                raise ValueError("No V2 ending available for this ring. Check the map or try another mode.")
            model = "Faxer V2"
            x, y = locked_inputs.pixels(key, native["spots"][0][:2])
            radius = parent.radius / 2.
        else:
            from . import locked_paths
            model = "Upgraded"
            x, y, radius = locked_paths.predict(key, observed, native)
    if not all(map(isfinite, (x, y, radius))) or not 0 < radius < parent.radius:
        raise ValueError("No usable hybrid prediction. Check both detected rings.")
    result = vision.RingCircle(parent.number + 1, float(x/scale), float(y/scale),
                               float(radius/scale), source="prediction:locked-hybrid")
    return result, model
