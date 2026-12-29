from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ring_console.invalid_zones import make_invalid_zone_mask
from ring_console import trial


RING_DIAMETERS_M = {
    1: 1000.0,
    2: 650.0,
    3: 400.0,
    4: 200.0,
    5: 100.0,
    6: 0.05,
}

DEBUG_DIR = Path(__file__).resolve().parents[1] / "work"


@dataclass
class CropInfo:
    x: int
    y: int
    width: int
    height: int
    mode: str


@dataclass
class RingCircle:
    number: int
    x: float
    y: float
    radius: float
    score: float = 0.0
    source: str = "detected"
    gap: float | None = None

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float32)

    def with_center(self, center: np.ndarray) -> "RingCircle":
        return RingCircle(
            number=self.number,
            x=float(center[0]),
            y=float(center[1]),
            radius=self.radius,
            score=self.score,
            source=self.source,
            gap=self.gap,
        )

    def to_json(self, crop: CropInfo | None = None) -> dict:
        ox = crop.x if crop else 0
        oy = crop.y if crop else 0
        data = {
            "number": self.number,
            "x": round(self.x + ox, 2),
            "y": round(self.y + oy, 2),
            "cropX": round(self.x, 2),
            "cropY": round(self.y, 2),
            "radius": round(self.radius, 2),
            "score": round(self.score, 4),
            "source": self.source,
        }
        if self.gap is not None:
            data["gap"] = round(self.gap, 2)
        return data


class ClippedMapError(ValueError):
    """The visible map panel is wider than the available image height."""


def analyze_image_bytes(
    image_bytes: bytes,
    first_ring: int = 1,
    stage: str = "predict",
    map_id: str | None = None,
    show_invalid_mask: bool = False,
    trial_ranking: bool = False,
    we_tuned: bool = False,
    field_grid: bool = False,
    locked_hybrid: bool = False,
) -> dict:
    started_at = time.perf_counter()
    image = decode_image(image_bytes)
    try:
        crop, crop_info = crop_map(image)
    except ClippedMapError as exc:
        return {
            "ok": False, "stage": stage, "code": "clipped-map", "error": str(exc),
            "candidateCount": 0, "rings": [], "predictions": [], "candidates": [],
            "elapsedMs": round((time.perf_counter() - started_at) * 1000),
        }
    save_debug_image("last_crop.png", crop)
    playable_mask, mask_info = make_invalid_zone_mask(crop.shape[:2], map_id)
    visible_invalid_mask = show_invalid_mask and bool(mask_info.get("enabled"))

    if stage == "crop":
        crop_overlay = apply_invalid_zone_overlay(crop, playable_mask, visible_invalid_mask)
        return {
            "ok": True,
            "stage": "crop",
            "crop": crop_info.__dict__,
            "mask": mask_info,
            "candidateCount": 0,
            "elapsedMs": round((time.perf_counter() - started_at) * 1000),
            "rings": [],
            "predictions": [],
            "candidates": [],
            "overlay": encode_png_data_url(crop_overlay),
        }

    detected = detect_split_hough_pair(crop, map_id) if first_ring == 1 else detect_later_pair(crop, first_ring)

    if len(detected) != 2:
        overlay = draw_overlay(
            crop,
            CropInfo(0, 0, crop.shape[1], crop.shape[0], crop_info.mode),
            [],
            [],
            [],
            playable_mask,
            visible_invalid_mask,
        )
        save_debug_image("last_overlay.png", overlay)
        return {
            "ok": False,
            "stage": stage,
            "error": "Could not confidently detect two rings from the cropped map.",
            "crop": crop_info.__dict__,
            "mask": mask_info,
            "candidateCount": len(detected),
            "elapsedMs": round((time.perf_counter() - started_at) * 1000),
            "rings": [],
            "predictions": [],
            "candidates": [],
            "overlay": encode_png_data_url(overlay),
        }

    detected_overlay = draw_overlay(
        crop,
        CropInfo(0, 0, crop.shape[1], crop.shape[0], crop_info.mode),
        detected,
        [],
        [],
        playable_mask,
        visible_invalid_mask,
    )

    if stage == "detect":
        save_debug_image("last_overlay.png", detected_overlay)
        return {
            "ok": True,
            "stage": "detect",
            "crop": crop_info.__dict__,
            "mask": mask_info,
            "candidateCount": len(detected),
            "elapsedMs": round((time.perf_counter() - started_at) * 1000),
            "rings": [ring.to_json() for ring in detected],
            "predictions": [],
            "candidates": [],
            "overlay": encode_png_data_url(detected_overlay),
        }

    details = {}
    if locked_hybrid:
        from . import locked
        if we_tuned or trial_ranking or field_grid:
            raise ValueError("Choose only one next-ring model.")
        winner, route = locked.predict(detected, map_id, crop_info.width)
        predictions, prediction_candidates = [winner], []
        details = {"model": "Locked Hybrid", "route": route}
    elif field_grid:
        from . import grid_model
        if we_tuned or trial_ranking:
            raise ValueError("Choose only one next-ring model.")
        predictions = [grid_model.predict(detected, map_id, crop_info.width)]
        prediction_candidates = []
        details = {"model": grid_model.METHOD}
    elif we_tuned:
        from . import worlds_edge
        if map_id != worlds_edge.MAP_ID or trial_ranking:
            raise ValueError("Choose World's Edge and disable the legacy trial for tuned predictions.")
        winner, analysis = worlds_edge.predict(detected, crop_info.width)
        predictions, prediction_candidates = [winner], []
        details = {"model": analysis["model"], "analysis": analysis}
    else:
        predictions, prediction_candidates = predict_sequence(
            detected, crop_info, playable_mask, bool(mask_info.get("enabled")),
            trial_map=map_id if trial_ranking else None,
        )
    overlay = draw_overlay(
        crop,
        CropInfo(0, 0, crop.shape[1], crop.shape[0], crop_info.mode),
        detected,
        predictions,
        prediction_candidates,
        playable_mask,
        visible_invalid_mask,
    )
    save_debug_image("last_overlay.png", overlay)

    return {
        "ok": True,
        "stage": "predict",
        **details,
        "crop": crop_info.__dict__,
        "mask": mask_info,
        "candidateCount": len(detected),
        "elapsedMs": round((time.perf_counter() - started_at) * 1000),
        "rings": [ring.to_json() for ring in detected],
        "predictions": [ring.to_json() for ring in predictions],
        "candidates": [ring.to_json() for ring in prediction_candidates],
        "overlay": encode_png_data_url(overlay),
    }


def decode_image(image_bytes: bytes) -> np.ndarray:
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file was not a readable image.")
    return image


def save_debug_image(name: str, image: np.ndarray) -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_DIR / name), image)


def crop_map(image: np.ndarray) -> tuple[np.ndarray, CropInfo]:
    h, w = image.shape[:2]
    bottom = detect_bottom_hud(image)
    detected = detect_map_bounds(image, bottom)

    if detected is not None:
        x, y, size = detected
        crop = image[y : y + size, x : x + size].copy()
        return crop, CropInfo(x, y, size, size, "detected-map")

    size = int(min(w, bottom))
    x = max(0, (w - size) // 2)
    y = 0
    crop = image[y : y + size, x : x + size].copy()
    return crop, CropInfo(x, y, size, size, "fallback-center-map")


def detect_bottom_hud(image: np.ndarray) -> int:
    h, w = image.shape[:2]
    if w <= h:
        return h
    # White controls in the black footer can raise its mean above the map's.
    # Measure how much of each row is lit, ignoring the side panels.
    start = int(h * 0.80)
    center = image[start:, (w - h) // 2 : (w + h) // 2]
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    rows = np.flatnonzero((gray > 12).mean(axis=1) > 0.5)
    return start + int(rows[-1]) + 1 if rows.size else h


def detect_map_bounds(image: np.ndarray, bottom: int) -> tuple[int, int, int] | None:
    h, w = image.shape[:2]
    top = 0
    expected_size = min(w, bottom - top)
    if expected_size < 300 or w <= expected_size:
        return None

    work = image[top:bottom, :, :]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    # The panel border can be a single sharp column. Smoothing across it
    # makes broad edges in the background look stronger than the map.
    vertical_diff = np.abs(np.diff(gray.astype(np.int16), axis=1)).mean(axis=0)

    expected_left = int(round((w - expected_size) / 2))
    expected_right = expected_left + expected_size
    search_pad = max(8, int(expected_size * 0.04))

    left = strongest_boundary_near(vertical_diff, expected_left, search_pad)
    right = strongest_boundary_near(vertical_diff, expected_right, search_pad)
    if left is None or right is None:
        return None

    left += 1
    right += 1
    detected_size = right - left
    if bottom < h and detected_size - bottom > max(3, 0.005 * detected_size):
        raise ClippedMapError(
            "The map appears cut off. Capture the entire fully zoomed-out map, including the top edge."
        )
    size_error = abs(detected_size - expected_size) / max(expected_size, 1)
    if size_error > 0.02:
        return None

    size = expected_size
    x = int(round((left + right - size) / 2))
    y = top

    if x < 0 or y < 0 or x + size > w or y + size > h:
        return None

    return x, y, size


def strongest_boundary_near(signal: np.ndarray, expected: int, pad: int) -> int | None:
    start = max(0, expected - pad)
    end = min(len(signal), expected + pad)
    if end <= start:
        return None

    local = signal[start:end]
    if local.size == 0:
        return None

    threshold = max(8.0, float(np.percentile(signal, 78)))
    index = int(np.argmax(local)) + start
    if signal[index] < threshold:
        return None

    return index


def resize_for_detection(crop: np.ndarray) -> tuple[np.ndarray, float]:
    max_dimension = max(crop.shape[:2])
    target_max = 680
    if max_dimension <= target_max:
        return crop, 1.0

    scale = target_max / max_dimension
    width = max(1, int(round(crop.shape[1] * scale)))
    height = max(1, int(round(crop.shape[0] * scale)))
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    return resized, scale


def circle_within_crop_margin(
    x: float,
    y: float,
    radius: float,
    shape: tuple[int, int],
    margin_fraction: float,
) -> bool:
    h, w = shape
    margin = min(h, w) * margin_fraction
    return (
        x - radius >= -margin
        and y - radius >= -margin
        and x + radius <= w + margin
        and y + radius <= h + margin
    )


def detect_split_hough_pair(crop: np.ndarray, map_id: str | None = None) -> list[RingCircle]:
    """Detect R1 and the revealed R2 without imposing a radius from the predictor."""
    # Hough only proposes circles. Keep the search bounded even on 4K captures,
    # then measure the two different transitions on the original pixels.
    small, scale = resize_for_detection(crop)
    size = min(small.shape[:2])
    if size < 100:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
    storm = cv2.subtract(small[:, :, 2], small[:, :, 1])
    intensity = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def candidates(channel: np.ndarray, outer: bool, low: float, high: float) -> list[RingCircle]:
        found = cv2.HoughCircles(
            cv2.GaussianBlur(channel, (5, 5), 1.0),
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=size * 0.065,
            param1=50 if outer else 75,
            param2=30,
            minRadius=round(size * low),
            maxRadius=round(size * high),
        )
        if found is None:
            return []

        rings = []
        for x, y, radius in (found[0, :40] / scale).tolist():
            if not circle_within_crop_margin(x, y, radius, crop.shape[:2], 0.04):
                continue
            ring = RingCircle(1 if outer else 2, x, y, radius, source="storm-edge" if outer else "pale-edge")
            score = boundary_support(crop, gray, saturation, ring)
            if score < 0.4:
                continue
            ring.score = score
            rings.append(ring)
        return rings

    parents = candidates(storm, True, 0.19, 0.38)
    if not parents:
        return []

    def select_pair(children: list[RingCircle]) -> list[RingCircle]:
        best_pair = []
        best_score = 0.0
        for parent in parents:
            for child in children:
                if not 0.40 <= child.radius / parent.radius <= 0.78:
                    continue
                gap = ring_edge_gap(parent, child)
                if gap < -max(4.0, parent.radius * 0.04):
                    continue
                if parent.score + child.score > best_score:
                    best_score = parent.score + child.score
                    child.gap = gap
                    best_pair = [parent, child]
        return best_pair

    best_pair = select_pair(candidates(intensity, False, 0.08, 0.24))
    # On busy Storm Point maps, larger Hough votes can crowd out the pale
    # reveal. Retry in the R2 band only on a miss; never accept a raw retry.
    retry = not best_pair and map_id == "mp_rr_tropic_island_mu2"
    if retry:
        best_pair = select_pair(candidates(intensity, False, 0.11, 0.18))
    # A vote on the wrong side of a thick stroke can turn a touching pair
    # into a false gap. Only replace an already validated pair as a unit.
    if best_pair:
        parent = fit_rim(crop, best_pair[0], storm=True)
        child = fit_rim(crop, best_pair[1], storm=False)
        if parent and child and 0.40 <= child.radius / parent.radius <= 0.78:
            child.gap = ring_edge_gap(parent, child)
            if retry and (min(parent.score, child.score) < 0.60
                          or not 0.11 <= child.radius / min(crop.shape[:2]) <= 0.18
                          or child.gap < -max(2.0, parent.radius * 0.015)):
                return []
            if child.gap >= -max(4.0, parent.radius * 0.04):
                return [parent, child]
    return [] if retry else best_pair


def boundary_support(
    crop: np.ndarray, gray: np.ndarray, saturation: np.ndarray, ring: RingCircle
) -> float:
    """Fraction of the circumference with the expected inside/outside transition."""
    h, w = gray.shape
    angles = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    # Average narrow bands clear of the stroke; ignore rays leaving the map.
    offsets = np.array([0.005, 0.007, 0.009]) * min(h, w)
    radii = ring.radius + np.stack([-offsets, offsets])[:, :, None]
    xs = np.rint(ring.x + radii * np.cos(angles)).astype(int)
    ys = np.rint(ring.y + radii * np.sin(angles)).astype(int)
    valid = ((xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)).all(axis=(0, 1))
    if not valid.any():
        return 0.0
    idx = (ys[:, :, valid], xs[:, :, valid])

    def change(channel: np.ndarray) -> np.ndarray:
        inside, outside = channel[idx].mean(axis=1)
        return outside - inside

    if ring.number == 1:
        # The storm tints the *outside* red, even when its rim is nearly black.
        red = change(crop[:, :, 2])
        matches = (red > 20) & (red - change(crop[:, :, 1]) > 15)
    else:
        # Revealed safe area is lighter and less saturated just inside its rim.
        matches = (change(gray) < -12) & (change(saturation) > 12)
    return float(np.count_nonzero(matches) / angles.size)


def fit_rim(crop: np.ndarray, guess: RingCircle, storm: bool) -> RingCircle | None:
    """Refine a Hough proposal from independent radial transitions on the original map.

    The storm's inner edge loses blue/green as it darkens. The outer edge of
    the pale reveal loses brightness. Ignore text/icons by requiring agreement
    on the position of that transition around the circumference.
    """
    unit = min(crop.shape[:2]) / 1355
    theta = np.linspace(0, 2*np.pi, 180, endpoint=False)
    design = np.stack((np.cos(theta), np.sin(theta), np.ones_like(theta)), axis=1)
    x, y, radius = guess.x, guess.y, guess.radius
    # Coarse Hough centers can be a few pixels off and either side of the
    # thick rim can win. Work inward from a broad search to sub-stroke width.
    for width in (13, 6, 3):
        offsets = np.arange(-width-1, width+2) * unit
        xs = x + (radius + offsets[:, None]) * design[:, 0]
        ys = y + (radius + offsets[:, None]) * design[:, 1]
        samples = cv2.remap(crop, xs.astype(np.float32), ys.astype(np.float32),
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        signal = samples[:, :, :2 if storm else 3].mean(axis=2)
        drop = signal[:-2] - signal[2:]
        peak = drop.argmax(axis=0)
        rays = np.arange(len(theta))
        delta = offsets[peak+1]
        valid = drop[peak, rays] > (6 if storm else 12)
        # A few scattered arcs should not be enough to infer a circle.
        if valid.sum() < len(theta) * 0.32:
            return None
        for limit in (width, max(1.5, width * 0.45)):
            if valid.sum() < len(theta) * 0.24:
                return None
            shift = np.linalg.lstsq(design[valid], delta[valid], rcond=None)[0]
            valid &= np.abs(delta - design @ shift) <= limit * unit
        x, y, radius = np.array([x, y, radius]) + shift

    # Check the polarity and color of the actual rim, not just a Hough vote.
    offsets = np.array([-2.0, 2.0, 10.0])[:, None] * unit
    xs = x + (radius + offsets) * design[:, 0]
    ys = y + (radius + offsets) * design[:, 1]
    inside, outside, far = cv2.remap(crop, xs.astype(np.float32), ys.astype(np.float32),
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    if storm:
        hits = ((inside[:, :2] - outside[:, :2]).mean(axis=1) > 6) & (
            (far[:, 2] - inside[:, 2]) - (far[:, 1] - inside[:, 1]) > 14)
    else:
        hits = ((inside - outside).mean(axis=1) > 14) & (np.ptp(inside, axis=1) < 55)
    if hits.mean() < 0.44 or (hits.reshape(12, -1).mean(axis=1) >= 0.3).sum() < 7:
        return None
    return RingCircle(guess.number, float(x), float(y), float(radius), float(hits.mean()), guess.source)


def detect_later_pair(crop: np.ndarray, first_ring: int) -> list[RingCircle]:
    """Find the storm edge first, then search only its interior for the pale reveal."""
    small, scale = resize_for_detection(crop)
    size = min(small.shape[:2])
    if first_ring not in (2, 3) or size < 300:
        return []
    lo, hi = (0.115, 0.18) if first_ring == 2 else (0.063, 0.11)
    storm = cv2.subtract(small[:, :, 2], small[:, :, 1])
    proposals = cv2.HoughCircles(
        cv2.GaussianBlur(storm, (5, 5), 1), cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=size * 0.05, param1=50, param2=20,
        minRadius=round(lo * size), maxRadius=round(hi * size),
    )
    if proposals is None:
        return []

    parents = []
    for x, y, r in (proposals[0, :8] / scale).tolist():
        guess = RingCircle(first_ring, x, y, r, source="storm-edge")
        if not circle_within_crop_margin(x, y, r, crop.shape[:2], 0.04):
            continue
        parent = fit_rim(crop, guess, storm=True)
        if parent and lo <= parent.radius * scale / size <= hi:
            parents.append(parent)

    best = []
    for parent in parents:
        # Normalize just this patch so small late rings get enough Hough
        # votes without scaling up the entire screenshot.
        x0 = max(0, int(parent.x - parent.radius - 2))
        y0 = max(0, int(parent.y - parent.radius - 2))
        patch = crop[y0:int(parent.y + parent.radius + 3), x0:int(parent.x + parent.radius + 3)]
        factor = 130 / parent.radius
        gray = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), None, fx=factor, fy=factor)
        low, high = (0.43, 0.70) if first_ring == 2 else (0.39, 0.60)
        children = cv2.HoughCircles(
            cv2.GaussianBlur(gray, (5, 5), 1), cv2.HOUGH_GRADIENT,
            dp=1.1, minDist=13, param1=55, param2=18,
            minRadius=round(130 * low), maxRadius=round(130 * high),
        )
        if children is None:
            continue
        tolerance = max(2., parent.radius * 0.035)
        for x, y, r in (children[0, :16] / factor).tolist():
            guess = RingCircle(first_ring + 1, x + x0, y + y0, r, source="pale-edge")
            if ring_edge_gap(parent, guess) < -3 * tolerance:
                continue
            child = fit_rim(crop, guess, storm=False)
            if not child or not low <= child.radius / parent.radius <= high:
                continue
            child.gap = ring_edge_gap(parent, child)
            if child.gap < -tolerance:
                continue
            if not best or parent.score + child.score > best[0].score + best[1].score:
                best = [parent, child]
    return best


def predict_sequence(
    detected: list[RingCircle],
    crop: CropInfo,
    playable_mask: np.ndarray,
    mask_active: bool = False,
    trial_map: str | None = None,
) -> tuple[list[RingCircle], list[RingCircle]]:
    history = list(detected)
    map_center = np.array([crop.width / 2.0, crop.height / 2.0], dtype=np.float32)

    predictions: list[RingCircle] = []
    first_step_alternatives: list[RingCircle] = []

    while history[-1].number < 5:
        predicted, alternatives = predict_next(history, map_center, playable_mask, mask_active,
                                               trial_map=trial_map)
        predictions.append(predicted)
        history.append(predicted)

        if not first_step_alternatives:
            first_step_alternatives = alternatives
        if trial_map:
            # The experiment was trained for one step from two observed rings.
            break

    return predictions, first_step_alternatives


@dataclass(frozen=True)
class ScoredCandidate:
    """A fitted candidate before display filtering, with its scoring components."""

    circle: RingCircle
    prior: float
    geometry: float
    clamp_cost: float
    valid_center: bool
    valid_fraction: float
    zone_adjustment: float


def predict_next(
    history: list[RingCircle],
    map_center: np.ndarray,
    playable_mask: np.ndarray,
    mask_active: bool = False,
    trial_map: str | None = None,
) -> tuple[RingCircle, list[RingCircle]]:
    candidates = score_candidates(history, map_center, playable_mask, mask_active)
    if trial_map:
        selected = trial.rate(candidates, history[-2:], trial_map, playable_mask.shape[1])
        candidates.insert(0, candidates.pop(selected))
    ranked = sorted((item.circle for item in candidates),
                    key=lambda c: round(c.score, 7) if trial_map else c.score, reverse=True)
    winner = ranked[0]
    winner.source = f"prediction:{winner.source}"
    display_alternatives = [winner]
    for circle in ranked[1:]:
        if len(display_alternatives) >= 6:
            break
        if any(
            np.linalg.norm(circle.center - existing.center) < 8.0
            and abs(circle.radius - existing.radius) < 4.0
            for existing in display_alternatives
        ):
            continue
        display_alternatives.append(circle)
    return winner, display_alternatives


def score_candidates(
    history: list[RingCircle],
    map_center: np.ndarray,
    playable_mask: np.ndarray,
    mask_active: bool = False,
) -> list[ScoredCandidate]:
    """Return every candidate in generation order, including coincident circles."""
    prev = history[-2]
    current = history[-1]
    next_number = current.number + 1
    next_radius = current.radius * (
        RING_DIAMETERS_M[next_number] / RING_DIAMETERS_M[current.number]
    )

    anchor = map_center if len(history) == 2 else history[-3].center
    pull_vector = current.center - prev.center
    pull_length = float(np.linalg.norm(pull_vector))
    pull_unit, _ = normalized_vector(pull_vector)

    edge_gap = ring_edge_gap(prev, current)
    gap_threshold = max(6.0, prev.radius * 0.025)
    has_gap = edge_gap > gap_threshold
    near_tangent = not has_gap and edge_gap > -max(8.0, prev.radius * 0.04)
    current_max_pull = max(1.0, current.radius - next_radius)
    desired_gap = desired_child_gap(prev, current, next_radius, edge_gap, has_gap)
    desired_pull_distance = max(0.0, current.radius - next_radius - desired_gap)

    wiki_candidates: list[tuple[str, np.ndarray, float]] = []
    closest_edge_add: np.ndarray | None = None
    for vector_name, anchor_vector, vector_prior in wiki_anchor_vectors(anchor, prev, current):
        # The write-up uses V1 +/- V2 from the previous ring center. It also
        # calls out counterpulls, so we keep the opposite subtraction available.
        add_center = prev.center + anchor_vector + pull_vector
        if vector_name == "wiki-closest-edge":
            closest_edge_add = add_center
        wiki_candidates.extend(
            [
                (f"{vector_name}-add", add_center, vector_prior + 0.18),
                (f"{vector_name}-minus-pull", prev.center + anchor_vector - pull_vector, vector_prior - 0.08),
                (f"pull-minus-{vector_name}", prev.center + pull_vector - anchor_vector, vector_prior - 0.24),
            ]
        )

    gap_heading = current.center.copy()
    arc_heading: tuple[str, np.ndarray, float] | None = None
    near_tangent_arc: tuple[str, np.ndarray, float] | None = None
    near_tangent_soft_arc: tuple[str, np.ndarray, float] | None = None
    if pull_length > 0:
        gap_heading = current.center + pull_unit * desired_pull_distance
        if has_gap:
            arc_angle = np.deg2rad(30.0 + 32.0 * abs(float(pull_unit[0])))
            arc_unit = rotate_vector(pull_unit, float(arc_angle))
            arc_heading = (
                "thin-arc",
                current.center + arc_unit * desired_pull_distance,
                2.28,
            )
        elif near_tangent:
            vertical_sign = 1.0 if pull_unit[1] >= 0 else -1.0
            tangent_angle = -vertical_sign * np.deg2rad(58.0)
            tangent_unit = rotate_vector(pull_unit, float(tangent_angle))
            near_tangent_arc = (
                "near-tangent-arc",
                current.center + tangent_unit * (current_max_pull * 0.92),
                1.95,
            )
            near_tangent_soft_arc = (
                "near-tangent-soft-arc",
                current.center + tangent_unit * (current_max_pull * 0.68),
                0.92,
            )

    # If the observed rings have a gap, later zones should prefer the
    # minimum-gap heading without going all the way tangent to the current ring.
    center_scale = 0.25 if has_gap else 0.72
    soft_pull = current.center + pull_vector * center_scale
    closest_edge_heading: tuple[str, np.ndarray, float] | None = None
    if has_gap and closest_edge_add is not None:
        edge_unit, edge_distance = normalized_vector(closest_edge_add - current.center)
        if edge_distance > 0:
            horizontal_pull = abs(float(pull_unit[0]))
            edge_prior = 1.25 + horizontal_pull * 1.35
            closest_edge_heading = (
                "thin-edge",
                current.center + edge_unit * desired_pull_distance,
                edge_prior,
            )

    if has_gap:
        raw_candidates = [
            ("thin-side", gap_heading, 2.12),
            ("soft-pull", soft_pull, 1.16),
            ("center-up", current.center, 0.68),
            ("continue-pull", current.center + pull_vector, 0.28),
        ]
        if arc_heading is not None:
            raw_candidates.insert(1, arc_heading)
        if closest_edge_heading is not None:
            raw_candidates.insert(1, closest_edge_heading)
        raw_candidates.extend((name, center, prior * 0.74) for name, center, prior in wiki_candidates)
    else:
        raw_candidates = [
            ("continue-pull", current.center + pull_vector, 1.12),
            ("soft-pull", soft_pull, 0.62),
            ("center-up", current.center, 0.32),
        ]
        if near_tangent_arc is not None:
            raw_candidates.insert(0, near_tangent_arc)
        if near_tangent_soft_arc is not None:
            raw_candidates.insert(2, near_tangent_soft_arc)
        raw_candidates.extend((name, center, prior) for name, center, prior in wiki_candidates)

    scored: list[ScoredCandidate] = []

    for name, raw_center, prior in raw_candidates:
        candidate_desired_gap = desired_gap
        if has_gap and name == "thin-side":
            max_child_gap = max(0.0, current.radius - next_radius)
            candidate_desired_gap = min(
                max_child_gap * 0.62,
                max(desired_gap, current.radius * 0.15),
            )
        candidate_desired_pull_distance = max(
            0.0,
            current.radius - next_radius - candidate_desired_gap,
        )

        center, clamp_penalty = clamp_inside_parent(
            raw_center,
            current,
            next_radius,
            candidate_desired_gap,
        )
        playable = playable_fraction(center, next_radius, playable_mask)
        center_valid = center_in_mask(center, playable_mask)
        distance_from_current = float(np.linalg.norm(center - current.center))
        child_gap = current.radius - (distance_from_current + next_radius)

        direction_score = 0.0
        if pull_length > 0 and distance_from_current > 0:
            direction_score = float(
                np.dot((center - current.center) / distance_from_current, pull_vector / pull_length)
            )

        if has_gap:
            target_gap_score = max(
                0.0,
                1.0 - abs(child_gap - candidate_desired_gap) / max(candidate_desired_gap, 1.0),
            )
            pull_distance_score = max(
                0.0,
                1.0 - abs(distance_from_current - candidate_desired_pull_distance)
                / max(candidate_desired_pull_distance, 1.0),
            )
            math_score = (
                max(0.0, direction_score) * 0.42
                + target_gap_score * 0.38
                + pull_distance_score * 0.20
            )
        else:
            edge_score = min(1.0, distance_from_current / current_max_pull)
            math_score = edge_score * 0.55 + max(0.0, direction_score) * 0.35

        if "wiki" in name and not has_gap:
            math_score += 0.18

        clamp_weight = 1.55 if has_gap else (0.42 if "wiki" in name else 1.15)
        if mask_active:
            mask_weight = min(1.0, max(0.35, (next_number - 2) / 3.0))
            mask_adjustment = (0.12 if center_valid else -1.25) * mask_weight
            if playable < 0.5:
                mask_adjustment -= (0.5 - playable) * 0.65 * mask_weight
            else:
                mask_adjustment += (playable - 0.5) * 0.10 * mask_weight
            score = prior + 0.16 + math_score + mask_adjustment - clamp_penalty * clamp_weight
        else:
            mask_adjustment = playable * 0.25
            score = prior + playable * 0.25 + math_score - clamp_penalty * clamp_weight
        circle = RingCircle(
            next_number,
            float(center[0]),
            float(center[1]),
            float(next_radius),
            float(score),
            name,
            float(child_gap),
        )
        scored.append(ScoredCandidate(
            circle, prior, math_score, clamp_penalty * clamp_weight,
            center_valid, playable, mask_adjustment,
        ))
    return scored


def desired_child_gap(
    prev: RingCircle,
    current: RingCircle,
    child_radius: float,
    parent_gap: float,
    has_gap: bool,
) -> float:
    if not has_gap:
        return 0.0

    max_gap = max(0.0, current.radius - child_radius)
    scaled_parent_gap = parent_gap * (current.radius / max(prev.radius, 1.0))
    base_gap = current.radius * 0.09
    desired = max(10.0, base_gap, scaled_parent_gap * 0.50)

    # A gap between R1/R2 means avoid a true edge touch, but the thin side is
    # still the best heading. Keep only a modest buffer so the pull stays clear.
    return min(max_gap * 0.55, desired)


def wiki_anchor_vectors(
    anchor: np.ndarray,
    prev: RingCircle,
    current: RingCircle,
) -> list[tuple[str, np.ndarray, float]]:
    direction, distance_to_prev = normalized_vector(prev.center - anchor)
    if distance_to_prev == 0.0:
        return [("wiki-zero", np.zeros(2, dtype=np.float32), 0.2)]

    vectors: list[tuple[str, np.ndarray, float]] = []
    intersections = ray_circle_intersections(anchor, direction, current.center, current.radius)
    if intersections:
        near = intersections[0]
        vectors.append(("wiki-intersect-near", direction * near, 1.08))
        if len(intersections) > 1:
            vectors.append(("wiki-intersect-far", direction * intersections[-1], 0.58))

    edge_magnitude = abs(prev.radius - distance_to_prev)
    vectors.append(("wiki-closest-edge", direction * edge_magnitude, 1.0))
    vectors.append(("wiki-center", direction * distance_to_prev, 0.42))

    deduped: list[tuple[str, np.ndarray, float]] = []
    for name, vector, prior in vectors:
        if any(np.linalg.norm(vector - kept_vector) < 5.0 for _, kept_vector, _ in deduped):
            continue
        deduped.append((name, vector.astype(np.float32), prior))

    return deduped


def normalized_vector(vector: np.ndarray) -> tuple[np.ndarray, float]:
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        return np.zeros_like(vector, dtype=np.float32), 0.0
    return (vector / length).astype(np.float32), length


def rotate_vector(vector: np.ndarray, radians: float) -> np.ndarray:
    cos_angle = float(np.cos(radians))
    sin_angle = float(np.sin(radians))
    return np.array(
        [
            vector[0] * cos_angle - vector[1] * sin_angle,
            vector[0] * sin_angle + vector[1] * cos_angle,
        ],
        dtype=np.float32,
    )


def ray_circle_intersections(
    origin: np.ndarray,
    direction: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> list[float]:
    offset = origin - center
    b = 2.0 * float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - radius**2)
    discriminant = b * b - 4.0 * c
    if discriminant < 0.0:
        return []

    root = float(np.sqrt(discriminant))
    distances = [(-b - root) / 2.0, (-b + root) / 2.0]
    return sorted(distance for distance in distances if distance >= 0.0)


def clamp_inside_parent(
    center: np.ndarray,
    parent: RingCircle,
    child_radius: float,
    min_gap: float = 0.0,
) -> tuple[np.ndarray, float]:
    max_distance = max(0.0, parent.radius - child_radius - min_gap)
    vector = center - parent.center
    distance = float(np.linalg.norm(vector))

    if distance <= max_distance:
        return center.astype(np.float32), 0.0

    if distance == 0.0:
        return parent.center.copy(), 0.0

    clamped = parent.center + (vector / distance) * max_distance
    penalty = min(0.65, (distance - max_distance) / max(parent.radius, 1.0))
    return clamped.astype(np.float32), float(penalty)


def ring_edge_gap(parent: RingCircle, child: RingCircle) -> float:
    return float(parent.radius - (np.linalg.norm(child.center - parent.center) + child.radius))


def playable_fraction(center: np.ndarray, radius: float, playable_mask: np.ndarray) -> float:
    # Only examine the disk bounds. The same inclusive pixel test is used by
    # the frozen model; a full-size temporary per candidate is costly in WASM.
    h, w = playable_mask.shape[:2]
    x, y = center
    x0, x1 = max(0, int(x-radius)-1), min(w, int(x+radius)+2)
    y0, y1 = max(0, int(y-radius)-1), min(h, int(y+radius)+2)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2

    total = int(np.count_nonzero(circle))
    if total == 0:
        return 0.0

    playable = int(np.count_nonzero(circle & playable_mask[y0:y1, x0:x1]))
    return playable / total


def center_in_mask(center: np.ndarray, playable_mask: np.ndarray) -> bool:
    h, w = playable_mask.shape[:2]
    x = int(round(float(center[0])))
    y = int(round(float(center[1])))
    if x < 0 or y < 0 or x >= w or y >= h:
        return False
    return bool(playable_mask[y, x])


def draw_overlay(
    image: np.ndarray,
    crop: CropInfo,
    detected: list[RingCircle],
    predictions: list[RingCircle],
    alternatives: list[RingCircle],
    playable_mask: np.ndarray | None = None,
    show_invalid_mask: bool = False,
) -> np.ndarray:
    result = apply_invalid_zone_overlay(image, playable_mask, show_invalid_mask)
    overlay = result.copy()

    cv2.rectangle(
        result,
        (crop.x, crop.y),
        (crop.x + crop.width, crop.y + crop.height),
        (40, 190, 255),
        2,
    )

    palette = {
        1: (80, 230, 120),
        2: (255, 180, 70),
        3: (70, 80, 255),
        4: (220, 90, 230),
        5: (50, 220, 245),
    }

    for alt in alternatives:
        if alt.source.startswith("prediction"):
            continue
        draw_circle(overlay, crop, alt, (120, 120, 120), fill_alpha=False, thickness=1)

    for ring in detected:
        draw_circle(overlay, crop, ring, palette.get(ring.number, (255, 255, 255)), False, 4)

    for ring in predictions:
        draw_circle(overlay, crop, ring, palette.get(ring.number, (255, 255, 255)), False, 3)

    cv2.addWeighted(overlay, 0.78, result, 0.22, 0, result)

    all_rings = detected + predictions
    for ring in all_rings:
        color = palette.get(ring.number, (255, 255, 255))
        draw_label(result, crop, ring, color)

    if len(all_rings) >= 2:
        for start, end in zip(all_rings, all_rings[1:]):
            p1 = (int(start.x + crop.x), int(start.y + crop.y))
            p2 = (int(end.x + crop.x), int(end.y + crop.y))
            cv2.line(result, p1, p2, (245, 245, 245), 2, cv2.LINE_AA)
            cv2.circle(result, p2, 4, (245, 245, 245), -1, cv2.LINE_AA)

    return result


def apply_invalid_zone_overlay(
    image: np.ndarray,
    playable_mask: np.ndarray | None,
    enabled: bool,
) -> np.ndarray:
    result = image.copy()
    if not enabled or playable_mask is None:
        return result

    invalid = ~playable_mask.astype(bool)
    if not np.any(invalid):
        return result

    tinted = result.copy()
    tinted[invalid] = (35, 35, 235)
    cv2.addWeighted(tinted, 0.38, result, 0.62, 0, result)

    invalid_u8 = invalid.astype(np.uint8) * 255
    contours, _ = cv2.findContours(invalid_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 0, 255), 2, cv2.LINE_AA)
    return result


def draw_circle(
    image: np.ndarray,
    crop: CropInfo,
    ring: RingCircle,
    color: tuple[int, int, int],
    fill_alpha: bool,
    thickness: int,
) -> None:
    center = (int(round(ring.x + crop.x)), int(round(ring.y + crop.y)))
    radius = int(round(ring.radius))

    if fill_alpha:
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)

    cv2.circle(image, center, radius, color, thickness, cv2.LINE_AA)


def draw_label(
    image: np.ndarray,
    crop: CropInfo,
    ring: RingCircle,
    color: tuple[int, int, int],
) -> None:
    label = f"R{ring.number}"
    position = (int(ring.x + crop.x + 10), int(ring.y + crop.y - 10))
    cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, label, position, cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)


def encode_png_data_url(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode the result image.")

    payload = base64.b64encode(buffer).decode("ascii")
    return f"data:image/png;base64,{payload}"
