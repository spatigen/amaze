"""Automatic evaluation metrics for the AMAZE Queens puzzle benchmark.

Implements cell-level logical validity and pixel-wise fidelity metrics aligned
with Section 3.2 of "Probing Visual Planning in Image Editing Models" and the
``infer/maze_metrics.py`` reward interface:

- Logical validity (cell-level, using ``cell_map`` and ``sample_json``):
  - ``gt_cell_coverage`` (Coverage): ``|C_pred ∩ C_gt| / |C_gt|``
  - ``background_violation`` (Bg Violation): ``|C_pred \\ C_gt| / |C_bg|``
    where ``|C_bg| = N^2 - N`` (matches ``maze_metrics.py``)
  - ``pred_violation`` (Pred Violation): ``|C_pred \\ C_gt| / |C_pred|``
    (0.0 when ``|C_pred| == 0``)
  - ``pass_score``: ``max(0.0, gt_cell_coverage - background_violation)``
    (equals ``1.0`` if and only if ``C_pred == C_gt``)
  - ``exact_match``: ``1.0`` iff ``C_pred == C_gt`` else ``0.0``
  - ``valid_queens``: independent rule verification (exact count ``N``, one per
    row/column/region, no 8-neighbor touching)
- Pixel-wise fidelity (RGB mean squared error on ``[0, 1]`` scale):
  - ``mse_inside``: MSE over pixels in ground-truth queen cells
  - ``mse_outside``: MSE over pixels in non-queen cells
  - ``mse_solution``: MSE over the entire image

This module is deterministic, thread-safe, free of global mutable state, and
never writes debug images to the current working directory.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

try:
    import torch
except ImportError:  # pragma: no cover - optional for standalone CLI grading
    torch = None  # type: ignore[assignment]


# Empirically verified defaults across the 350 HF Queen test puzzles (4x4..10x10)
# and real image-editing model outputs.
DEFAULT_DARK_THRESHOLD: int = 90
DEFAULT_MIN_CONTRAST: float = 60.0
DEFAULT_MIN_DARK_RATIO: float = 0.05
DEFAULT_MAX_DARK_RATIO: float = 0.90
DEFAULT_MIN_CC_RATIO: float = 0.04
DEFAULT_BORDER_MARGIN_RATIO: float = 0.15
DEFAULT_BG_MARGIN_RATIO: float = 0.07


def parse_queen_sample_json(metadata_entry: Any) -> Dict[str, Any]:
    """Extract the Queens metadata dictionary from a sample metadata entry.

    Supports:
    - ``metadata_entry["sample_json"]`` as a JSON string or dict
    - ``metadata_entry["metadata"]`` containing ``"queens"`` (JSON string or dict)
    - Direct keys (``n``, ``queens``, ``regions``, ``width``, ``height``,
      ``cell_size``, ``queen_radius``) on ``metadata_entry`` itself.
    """
    if not isinstance(metadata_entry, dict):
        return {}

    for key in ("sample_json", "metadata"):
        raw = metadata_entry.get(key)
        if raw is None:
            continue
        parsed: Optional[Dict[str, Any]] = None
        if isinstance(raw, dict):
            parsed = raw
        elif isinstance(raw, str) and raw.strip():
            try:
                candidate = json.loads(raw)
                if isinstance(candidate, dict):
                    parsed = candidate
            except (json.JSONDecodeError, TypeError):
                parsed = None
        if parsed is not None:
            if key == "sample_json":
                # Merge top-level fallbacks if missing from sample_json
                merged = dict(parsed)
                for k in ("n", "width", "height"):
                    if k not in merged and metadata_entry.get(k) is not None:
                        merged[k] = metadata_entry[k]
                return merged
            if "queens" in parsed or "sample_json" in parsed:
                if "sample_json" in parsed:
                    return parse_queen_sample_json(parsed)
                return parsed

    direct: Dict[str, Any] = {}
    for k in ("n", "queens", "regions", "width", "height", "cell_size", "queen_radius"):
        if k in metadata_entry and metadata_entry[k] is not None:
            direct[k] = metadata_entry[k]
    return direct


def extract_queen_grid_size(metadata_entry: Any) -> Optional[int]:
    """Return grid size ``N`` for a Queens sample, or ``None`` if unavailable."""
    if not isinstance(metadata_entry, dict):
        return None
    parsed = parse_queen_sample_json(metadata_entry)
    n_val = parsed.get("n")
    if n_val is None:
        n_val = metadata_entry.get("n")
    if n_val is not None:
        try:
            n_int = int(n_val)
            if n_int > 0:
                return n_int
        except (TypeError, ValueError):
            pass
    queens = parsed.get("queens")
    if isinstance(queens, (list, tuple)) and len(queens) > 0:
        return len(queens)
    regions = parsed.get("regions")
    if isinstance(regions, (list, tuple)) and len(regions) > 0:
        return len(regions)
    return None


def is_queen_metadata(metadata_entry: Any) -> bool:
    """Return True if ``metadata_entry`` describes a Queens puzzle sample."""
    if not isinstance(metadata_entry, dict):
        return False
    parsed = parse_queen_sample_json(metadata_entry)
    if "queens" in parsed and isinstance(parsed["queens"], (list, tuple)):
        return True
    if "sample_json" in metadata_entry and metadata_entry["sample_json"] is not None:
        return True
    return False


def is_queen_dataset_path(dataset_path: Optional[Union[str, Path]]) -> bool:
    """Return True if ``dataset_path`` appears to point to a Queens dataset."""
    if not dataset_path:
        return False
    p = Path(str(dataset_path))
    parts = [part.lower() for part in p.parts]
    return any("queen" in part for part in parts)


def is_queen_dataset(dataset: Any) -> bool:
    """Auto-detect whether a dataset object holds Queens puzzle samples."""
    if dataset is None:
        return False

    for attr in ("dataset_path", "data_path"):
        path_val = getattr(dataset, attr, None)
        if is_queen_dataset_path(path_val):
            return True

    inner = getattr(dataset, "maze_dataset", dataset)
    inner_path = getattr(inner, "dataset_path", None)
    if is_queen_dataset_path(inner_path):
        return True

    df = getattr(inner, "data", None)
    if df is not None and hasattr(df, "columns"):
        cols = set(df.columns)
        if "sample_json" in cols:
            return True

    meta_list = getattr(inner, "metadata", None)
    if isinstance(meta_list, list) and len(meta_list) > 0:
        if is_queen_metadata(meta_list[0]):
            return True

    try:
        if len(dataset) > 0:
            first = dataset[0]
            if isinstance(first, dict):
                if is_queen_metadata(first) or is_queen_metadata(first.get("metadata")):
                    return True
    except Exception:
        pass

    return False


def _to_rgb_uint8(image_input: Any) -> np.ndarray:
    """Convert PIL Image, file path, base64 PNG, numpy array, or torch Tensor to RGB uint8 HWC."""
    if image_input is None:
        raise ValueError("image_input is None")

    if isinstance(image_input, Path):
        return np.array(Image.open(image_input).convert("RGB"), dtype=np.uint8)

    if isinstance(image_input, str):
        if os.path.exists(image_input):
            return np.array(Image.open(image_input).convert("RGB"), dtype=np.uint8)
        b64 = image_input.split(",", 1)[1] if image_input.startswith("data:") else image_input
        raw = base64.b64decode(b64)
        return np.array(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)

    if isinstance(image_input, Image.Image):
        return np.array(image_input.convert("RGB"), dtype=np.uint8)

    if torch is not None and isinstance(image_input, torch.Tensor):
        t = image_input.detach().cpu()
        if t.ndim == 4:
            t = t.squeeze(0)
        arr = t.float().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
            arr = arr.transpose(1, 2, 0)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.size > 0 and arr.max() <= 1.0:
            arr = arr * 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)

    arr = np.asarray(image_input)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]

    if np.issubdtype(arr.dtype, np.floating):
        if arr.size > 0 and arr.max() <= 1.0:
            arr = arr * 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr.astype(np.uint8)


def _resize_rgb(image_rgb: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize RGB uint8 image to ``target_size=(H, W)`` using area downscale / cubic upscale."""
    target_h, target_w = int(target_size[0]), int(target_size[1])
    h, w = image_rgb.shape[:2]
    if (h, w) == (target_h, target_w):
        return image_rgb
    interp = cv2.INTER_AREA if (h > target_h or w > target_w) else cv2.INTER_CUBIC
    return cv2.resize(image_rgb, (target_w, target_h), interpolation=interp)


def decode_queen_cell_map(
    cell_map_input: Any,
    n: Optional[int] = None,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Decode a Queens RGB-encoded cell map to integer cell IDs ``row * n + col``.

    Encoding matches ``queen-generator/convert_queen_to_parquet.py``:
    ``R = id & 255``, ``G = (id >> 8) & 255``, ``B = (id >> 16) & 255``.
    Cell IDs start at ``0`` (top-left cell ``(0, 0)``).

    If ``cell_map_input`` is ``None``, constructs an exact uniform ``N x N`` grid
    for ``target_size=(H, W)``. Resizing always uses ``cv2.INTER_NEAREST``.
    """
    if cell_map_input is None:
        if n is None or target_size is None:
            raise ValueError("n and target_size must be provided when cell_map_input is None")
        h, w = int(target_size[0]), int(target_size[1])
        ys = (np.arange(h, dtype=np.int32) * n // h)[:, None]
        xs = (np.arange(w, dtype=np.int32) * n // w)[None, :]
        return (ys * n + xs).astype(np.int32)

    rgb = _to_rgb_uint8(cell_map_input)
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)
    cell_ids = r | (g << 8) | (b << 16)

    if target_size is not None:
        target_h, target_w = int(target_size[0]), int(target_size[1])
        if cell_ids.shape != (target_h, target_w):
            cell_ids = cv2.resize(
                cell_ids, (target_w, target_h), interpolation=cv2.INTER_NEAREST
            ).astype(np.int32)
    return cell_ids


def detect_queen_cells(
    image_rgb: np.ndarray,
    cell_ids: np.ndarray,
    n: int,
    dark_threshold: int = DEFAULT_DARK_THRESHOLD,
    min_contrast: float = DEFAULT_MIN_CONTRAST,
    min_dark_ratio: float = DEFAULT_MIN_DARK_RATIO,
    max_dark_ratio: float = DEFAULT_MAX_DARK_RATIO,
    min_cc_ratio: float = DEFAULT_MIN_CC_RATIO,
    border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
    bg_margin_ratio: float = DEFAULT_BG_MARGIN_RATIO,
) -> Tuple[Set[int], Dict[int, Dict[str, float]]]:
    """Detect the set of cell IDs containing a solid dark queen circle.

    Uses a single-pass boundary distance transform over ``cell_ids`` to erode
    each cell interior away from dark grid lines, morphological opening to
    remove thin noise, contrast filtering against the cell background to reject
    collapsed all-black images and faint translucent ghosts, and connected-
    component area filtering to reject scattered specks.

    Note: ``cell_id == 0`` (top-left cell ``(0, 0)``) is a valid cell and is
    never discarded.
    """
    h, w = image_rgb.shape[:2]
    if cell_ids.shape != (h, w):
        cell_ids = cv2.resize(
            cell_ids.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)
    else:
        cell_ids = cell_ids.astype(np.int32, copy=False)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    cell_size_est = min(h, w) / max(n, 1)

    k = max(3, int(round(cell_size_est * 0.05)) | 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    dark_raw = (gray < dark_threshold).astype(np.uint8) * 255
    dark_clean = cv2.morphologyEx(dark_raw, cv2.MORPH_OPEN, kernel) > 0

    # Single O(H * W) pass boundary mask + Euclidean distance transform
    boundary = np.zeros((h, w), dtype=bool)
    boundary[0, :] = True
    boundary[-1, :] = True
    boundary[:, 0] = True
    boundary[:, -1] = True
    if h > 1:
        diff_v = cell_ids[1:, :] != cell_ids[:-1, :]
        boundary[1:, :] |= diff_v
        boundary[:-1, :] |= diff_v
    if w > 1:
        diff_h = cell_ids[:, 1:] != cell_ids[:, :-1]
        boundary[:, 1:] |= diff_h
        boundary[:, :-1] |= diff_h

    dist = cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_L2, 3)
    erode_px = max(2.0, cell_size_est * border_margin_ratio)
    bg_erode_px = max(1.0, cell_size_est * bg_margin_ratio)
    inner_all = dist >= erode_px
    bg_all = dist >= bg_erode_px

    # Shift cell IDs by +1 so find_objects indexes cid=0 at index 0
    slices = ndimage.find_objects(cell_ids + 1)

    detected: Set[int] = set()
    details: Dict[int, Dict[str, float]] = {}

    for cid in range(n * n):
        if cid >= len(slices) or slices[cid] is None:
            continue
        sy, sx = slices[cid]
        sub_cid = cell_ids[sy, sx] == cid
        inner = sub_cid & inner_all[sy, sx]
        inner_sum = int(inner.sum())
        if inner_sum == 0:
            inner = sub_cid
            inner_sum = int(inner.sum())
            if inner_sum == 0:
                continue

        sub_dark = dark_clean[sy, sx] & inner
        dark_sum = int(sub_dark.sum())
        dark_ratio = float(dark_sum) / float(inner_sum)
        if not (min_dark_ratio <= dark_ratio <= max_dark_ratio):
            continue

        bg_region = sub_cid & bg_all[sy, sx]
        if not bg_region.any():
            bg_region = sub_cid
        sub_gray = gray[sy, sx]
        bg_p90 = float(np.percentile(sub_gray[bg_region], 90))
        dark_med = float(np.median(sub_gray[sub_dark]))
        contrast = bg_p90 - dark_med
        if contrast < min_contrast:
            continue

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            sub_dark.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            continue
        max_cc_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        max_cc_ratio = float(max_cc_area) / float(inner_sum)
        if max_cc_ratio < min_cc_ratio:
            continue

        detected.add(cid)
        details[cid] = {
            "dark_ratio": dark_ratio,
            "max_cc_ratio": max_cc_ratio,
            "contrast": contrast,
            "bg_p90": bg_p90,
            "dark_median": dark_med,
        }

    return detected, details


def check_queen_constraints(
    pred_cells: Iterable[int],
    n: int,
    regions: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Independently verify all Queens puzzle rules on a set of cell IDs."""
    unique_cells = sorted(set(int(c) for c in pred_cells if 0 <= int(c) < n * n))
    coords = [(cid // n, cid % n) for cid in unique_cells]

    count_ok = len(coords) == n
    rows_ok = count_ok and len({r for r, _ in coords}) == n
    cols_ok = count_ok and len({c for _, c in coords}) == n

    regions_ok: Optional[bool]
    if regions is not None and len(regions) == n:
        try:
            regions_ok = count_ok and len({regions[r][c] for r, c in coords}) == n
        except (IndexError, TypeError):
            regions_ok = False
    else:
        regions_ok = None

    non_adjacent_ok = True
    for i in range(len(coords)):
        r1, c1 = coords[i]
        for j in range(i + 1, len(coords)):
            r2, c2 = coords[j]
            if max(abs(r1 - r2), abs(c1 - c2)) <= 1:
                non_adjacent_ok = False
                break
        if not non_adjacent_ok:
            break

    all_valid = (
        count_ok
        and rows_ok
        and cols_ok
        and non_adjacent_ok
        and (True if regions_ok is None else regions_ok)
    )
    return {
        "count_ok": count_ok,
        "rows_ok": rows_ok,
        "cols_ok": cols_ok,
        "regions_ok": regions_ok,
        "non_adjacent_ok": non_adjacent_ok,
        "all_valid": all_valid,
    }


def compute_queen_mse(
    generated_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    cell_ids: np.ndarray,
    gt_cells: Set[int],
) -> Tuple[float, float, float]:
    """Compute per-pixel RGB-mean MSE inside GT queen cells, outside, and overall."""
    h, w = reference_rgb.shape[:2]
    gen_resized = _resize_rgb(generated_rgb, (h, w))
    if cell_ids.shape != (h, w):
        cell_ids = cv2.resize(
            cell_ids.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)

    gen_f = gen_resized.astype(np.float32) / 255.0
    ref_f = reference_rgb.astype(np.float32) / 255.0
    diff_sq = (gen_f - ref_f) ** 2

    if len(gt_cells) > 0:
        solution_mask = np.isin(cell_ids, list(gt_cells))
    else:
        solution_mask = np.zeros((h, w), dtype=bool)

    mse_inside = float(diff_sq[solution_mask].mean()) if solution_mask.any() else 0.0
    inv_mask = ~solution_mask
    mse_outside = float(diff_sq[inv_mask].mean()) if inv_mask.any() else 0.0
    mse_solution = float(diff_sq.mean())
    return mse_inside, mse_outside, mse_solution


def render_queen_eval_visualization(
    image_rgb: np.ndarray,
    cell_ids: np.ndarray,
    gt_cells: Set[int],
    pred_cells: Set[int],
    thickness: Optional[int] = None,
) -> np.ndarray:
    """Render evaluation overlay matching Paper Figure 2 (yellow=TP, red=FP)."""
    vis = image_rgb.copy()
    h, w = vis.shape[:2]
    if cell_ids.shape != (h, w):
        cell_ids = cv2.resize(
            cell_ids.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)

    if thickness is None:
        max_cid = int(cell_ids.max()) if cell_ids.size > 0 else 0
        n_est = max(1, int(round((max_cid + 1) ** 0.5)))
        thickness = max(2, int(round(min(h, w) / n_est * 0.06)))

    slices = ndimage.find_objects(cell_ids + 1)
    for cid in sorted(pred_cells):
        if cid < 0 or cid >= len(slices) or slices[cid] is None:
            continue
        sy, sx = slices[cid]
        y0, y1 = int(sy.start), int(sy.stop) - 1
        x0, x1 = int(sx.start), int(sx.stop) - 1
        color = (255, 255, 0) if cid in gt_cells else (255, 0, 0)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, thickness=thickness)
    return vis


def evaluate_queen_sample(
    generated_image: Any,
    metadata_entry: Dict[str, Any],
    dark_threshold: int = DEFAULT_DARK_THRESHOLD,
    min_contrast: float = DEFAULT_MIN_CONTRAST,
    min_dark_ratio: float = DEFAULT_MIN_DARK_RATIO,
    max_dark_ratio: float = DEFAULT_MAX_DARK_RATIO,
    min_cc_ratio: float = DEFAULT_MIN_CC_RATIO,
    border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
    bg_margin_ratio: float = DEFAULT_BG_MARGIN_RATIO,
    return_vis: bool = False,
) -> Dict[str, Any]:
    """Evaluate a single generated Queens puzzle image against ground-truth metadata."""
    parsed = parse_queen_sample_json(metadata_entry)
    n = extract_queen_grid_size(metadata_entry)
    if n is None or n <= 0:
        raise ValueError("Could not determine grid size 'n' from Queens metadata.")

    gt_queens_raw = parsed.get("queens")
    if not isinstance(gt_queens_raw, (list, tuple)) or len(gt_queens_raw) == 0:
        raise ValueError("Missing 'queens' ground-truth coordinates in Queens metadata.")

    gt_coords = sorted((int(r), int(c)) for r, c in gt_queens_raw)
    gt_cells = {r * n + c for r, c in gt_coords}
    regions = parsed.get("regions")

    # Determine target resolution (H, W)
    ref_sol_input = metadata_entry.get("sol_img")
    ref_sol_rgb = _to_rgb_uint8(ref_sol_input) if ref_sol_input is not None else None

    target_h = parsed.get("height")
    target_w = parsed.get("width")
    if target_h is not None and target_w is not None:
        target_size = (int(target_h), int(target_w))
    elif ref_sol_rgb is not None:
        target_size = (ref_sol_rgb.shape[0], ref_sol_rgb.shape[1])
    elif metadata_entry.get("cell_map") is not None:
        cm_rgb = _to_rgb_uint8(metadata_entry["cell_map"])
        target_size = (cm_rgb.shape[0], cm_rgb.shape[1])
    else:
        gen_tmp = _to_rgb_uint8(generated_image)
        target_size = (gen_tmp.shape[0], gen_tmp.shape[1])

    gen_rgb = _resize_rgb(_to_rgb_uint8(generated_image), target_size)
    cell_ids = decode_queen_cell_map(
        metadata_entry.get("cell_map"), n=n, target_size=target_size
    )

    pred_cells, cell_details = detect_queen_cells(
        gen_rgb,
        cell_ids,
        n=n,
        dark_threshold=dark_threshold,
        min_contrast=min_contrast,
        min_dark_ratio=min_dark_ratio,
        max_dark_ratio=max_dark_ratio,
        min_cc_ratio=min_cc_ratio,
        border_margin_ratio=border_margin_ratio,
        bg_margin_ratio=bg_margin_ratio,
    )

    tp = len(pred_cells & gt_cells)
    fp = len(pred_cells - gt_cells)
    num_gt = len(gt_cells)
    num_bg = max(0, n * n - num_gt)
    num_pred = len(pred_cells)

    gt_cell_coverage = float(tp) / float(num_gt) if num_gt > 0 else 0.0
    background_violation = float(fp) / float(num_bg) if num_bg > 0 else 0.0
    pred_violation = float(fp) / float(num_pred) if num_pred > 0 else 0.0
    pass_score = max(0.0, gt_cell_coverage - background_violation)
    exact_match = 1.0 if pred_cells == gt_cells else 0.0

    constraints = check_queen_constraints(pred_cells, n=n, regions=regions)
    valid_queens = 1.0 if constraints["all_valid"] else 0.0

    if ref_sol_rgb is not None:
        ref_sol_resized = _resize_rgb(ref_sol_rgb, target_size)
        mse_inside, mse_outside, mse_solution = compute_queen_mse(
            gen_rgb, ref_sol_resized, cell_ids, gt_cells
        )
    else:
        mse_inside, mse_outside, mse_solution = 0.0, 0.0, 0.0

    pred_coords = sorted([cid // n, cid % n] for cid in pred_cells)
    result: Dict[str, Any] = {
        "n": n,
        "gt_cell_coverage": gt_cell_coverage,
        "background_violation": background_violation,
        "pred_violation": pred_violation,
        "pass_score": pass_score,
        "exact_match": exact_match,
        "valid_queens": valid_queens,
        "mse_inside": mse_inside,
        "mse_outside": mse_outside,
        "mse_solution": mse_solution,
        "num_pred_queens": num_pred,
        "num_gt_queens": num_gt,
        "pred_queens": pred_coords,
        "gt_queens": [[r, c] for r, c in gt_coords],
        "constraints": constraints,
        "cell_details": cell_details,
    }
    if return_vis:
        result["vis_rgb"] = render_queen_eval_visualization(
            gen_rgb, cell_ids, gt_cells, pred_cells
        )
    return result


class QueenRewardFunction:
    """Batch reward/metric evaluator for Queens puzzle generation.

    Mirrors ``MazeRewardFunction`` in ``infer/maze_metrics.py`` so it can be
    dropped directly into ``infer_bagel.py``, ``infer_qwen.py``,
    ``infer_janus.py``, and ``infer_api.py``.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        dark_threshold: int = DEFAULT_DARK_THRESHOLD,
        min_contrast: float = DEFAULT_MIN_CONTRAST,
        min_dark_ratio: float = DEFAULT_MIN_DARK_RATIO,
        max_dark_ratio: float = DEFAULT_MAX_DARK_RATIO,
        min_cc_ratio: float = DEFAULT_MIN_CC_RATIO,
        border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
        bg_margin_ratio: float = DEFAULT_BG_MARGIN_RATIO,
    ):
        self.weights = weights
        self.dark_threshold = dark_threshold
        self.min_contrast = min_contrast
        self.min_dark_ratio = min_dark_ratio
        self.max_dark_ratio = max_dark_ratio
        self.min_cc_ratio = min_cc_ratio
        self.border_margin_ratio = border_margin_ratio
        self.bg_margin_ratio = bg_margin_ratio

    def __call__(
        self,
        images: Any,
        prompts: Sequence[str],
        metadata: Sequence[Dict[str, Any]],
        only_strict: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        batch_size = len(prompts)
        mse_inside = np.zeros(batch_size, dtype=np.float64)
        mse_outside = np.zeros(batch_size, dtype=np.float64)
        mse_solution = np.zeros(batch_size, dtype=np.float64)
        gt_cell_coverage = np.zeros(batch_size, dtype=np.float64)
        background_violation = np.zeros(batch_size, dtype=np.float64)
        pred_violation = np.zeros(batch_size, dtype=np.float64)
        pass_score = np.zeros(batch_size, dtype=np.float64)
        exact_match = np.zeros(batch_size, dtype=np.float64)
        valid_queens = np.zeros(batch_size, dtype=np.float64)
        num_pred_queens = np.zeros(batch_size, dtype=np.float64)
        num_gt_queens = np.zeros(batch_size, dtype=np.float64)

        for i in range(batch_size):
            try:
                single_img = images[i]
                res = evaluate_queen_sample(
                    single_img,
                    metadata[i],
                    dark_threshold=self.dark_threshold,
                    min_contrast=self.min_contrast,
                    min_dark_ratio=self.min_dark_ratio,
                    max_dark_ratio=self.max_dark_ratio,
                    min_cc_ratio=self.min_cc_ratio,
                    border_margin_ratio=self.border_margin_ratio,
                    bg_margin_ratio=self.bg_margin_ratio,
                )
                mse_inside[i] = res["mse_inside"]
                mse_outside[i] = res["mse_outside"]
                mse_solution[i] = res["mse_solution"]
                gt_cell_coverage[i] = res["gt_cell_coverage"]
                background_violation[i] = res["background_violation"]
                pred_violation[i] = res["pred_violation"]
                pass_score[i] = res["pass_score"]
                exact_match[i] = res["exact_match"]
                valid_queens[i] = res["valid_queens"]
                num_pred_queens[i] = float(res["num_pred_queens"])
                num_gt_queens[i] = float(res["num_gt_queens"])
            except Exception as exc:
                print(f"Error processing Queen sample {i}: {exc}")

        if self.weights is not None:
            w_sol = float(self.weights.get("solution_space", 0.0))
            w_cov = float(self.weights.get("gt_cell_coverage", 1.0))
            w_bg = float(self.weights.get("background_violation", -1.0))
            combined = (
                w_sol * (mse_inside + mse_outside)
                + w_cov * gt_cell_coverage
                + w_bg * background_violation
            )
            avg_scores = np.clip(combined, 0.0, None)
        else:
            avg_scores = pass_score.copy()

        rewards: Dict[str, np.ndarray] = {
            "avg": avg_scores,
            "mse_inside": mse_inside,
            "mse_outside": mse_outside,
            "mse_solution": mse_solution,
            "gt_cell_coverage": gt_cell_coverage,
            "background_violation": background_violation,
            "pred_violation": pred_violation,
            "pass_score": pass_score,
            "exact_match": exact_match,
            "valid_queens": valid_queens,
            "num_pred_queens": num_pred_queens,
            "num_gt_queens": num_gt_queens,
        }

        reward_metadata: Dict[str, Any] = {
            "weights": self.weights,
            "mean_mse_inside": float(np.mean(mse_inside)) if batch_size > 0 else 0.0,
            "mean_mse_outside": float(np.mean(mse_outside)) if batch_size > 0 else 0.0,
            "mean_mse_solution": float(np.mean(mse_solution)) if batch_size > 0 else 0.0,
            "mean_gt_cell_coverage": float(np.mean(gt_cell_coverage)) if batch_size > 0 else 0.0,
            "mean_background_violation": float(np.mean(background_violation)) if batch_size > 0 else 0.0,
            "mean_pred_violation": float(np.mean(pred_violation)) if batch_size > 0 else 0.0,
            "mean_pass_score": float(np.mean(pass_score)) if batch_size > 0 else 0.0,
            "mean_exact_match": float(np.mean(exact_match)) if batch_size > 0 else 0.0,
            "mean_valid_queens": float(np.mean(valid_queens)) if batch_size > 0 else 0.0,
            "mean_combined": float(np.mean(avg_scores)) if batch_size > 0 else 0.0,
        }
        return rewards, reward_metadata


def create_queen_reward_function(config: Any = None):
    """Factory matching ``create_maze_reward_function(config=None)``."""
    weights = None
    if config is not None and hasattr(config, "reward_weights"):
        weights = dict(config.reward_weights)

    queen_reward = QueenRewardFunction(weights=weights)

    def _fn(images, prompts, metadata, ref_images=None, only_strict: bool = True):
        return queen_reward(images, prompts, metadata, only_strict=only_strict)

    return _fn


def queen_metric(device: Any = None):
    """Factory matching ``maze_metric(device)`` returning ``(scores, rewards_dict)``."""
    queen_reward_fn = create_queen_reward_function()

    def _fn(images, prompts, metadata, ref_images=None, only_strict: bool = True):
        if torch is not None and isinstance(images, torch.Tensor) and images.device != torch.device("cpu"):
            images = images.cpu()
        rewards_dict, _ = queen_reward_fn(images, prompts, metadata, ref_images, only_strict)
        return rewards_dict["avg"], rewards_dict

    return _fn
