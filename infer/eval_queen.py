#!/usr/bin/env python3
"""Standalone offline grader for AMAZE Queens puzzle predictions.

Evaluates generated Queens solution images against a parquet dataset (either
the Hugging Face ``queen/queen-dataset/queen_dataset_test.parquet`` file or a
directory produced by ``queen-generator/convert_queen_to_parquet.py``) without
requiring PyTorch or CUDA.

Examples:
    python infer/eval_queen.py \\
        --dataset_path /path/to/queen_dataset_test.parquet \\
        --image_dir /path/to/generated_images \\
        --output_json ./queen_eval_results.json \\
        --pass_k 5

    python infer/eval_queen.py \\
        --dataset_path /path/to/queen/queen-dataset \\
        --split test \\
        --predictions_jsonl ./predictions.jsonl \\
        --save_vis_dir ./vis_overlays
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Ensure repository root is importable when invoked as `python infer/eval_queen.py`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from infer.queen_metrics import (
    DEFAULT_BORDER_MARGIN_RATIO,
    DEFAULT_DARK_THRESHOLD,
    DEFAULT_MIN_CONTRAST,
    DEFAULT_MIN_DARK_RATIO,
    evaluate_queen_sample,
    extract_queen_grid_size,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
SKIP_SUFFIXES = ("_input", "_gt", "_vis")


def resolve_parquet_path(dataset_path: UnionPath, split: str = "test") -> Path:
    """Resolve a parquet file from a direct file path or dataset directory."""
    p = Path(dataset_path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise FileNotFoundError(f"Dataset path not found: {p}")

    candidates = [
        p / f"queen_dataset_{split}.parquet",
        p / f"maze_dataset_{split}.parquet",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    checked = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"No parquet file found for split='{split}'. Checked: {checked}")


UnionPath = str


def discover_predictions_from_dir(
    image_dir: Path, sample_ids: Sequence[str]
) -> Dict[str, List[Tuple[int, Path]]]:
    """Match generated image files in ``image_dir`` to dataset sample IDs.

    Supported naming patterns (case-insensitive extensions):
    - ``{size}_{id}_attempt{NNN}.{ext}`` (e.g. ``5x5_level_5_0033_attempt001.jpg``,
      ``5×5_level_5_0033_attempt001.png``)
    - ``{id}_attempt{NNN}.{ext}``
    - ``{id}.{ext}``

    Reference / overlay files ending in ``_input``, ``_gt``, or ``_vis`` are skipped.
    """
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    all_images: List[Path] = []
    for entry in sorted(image_dir.iterdir()):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in IMAGE_EXTS:
            continue
        stem_lower = entry.stem.lower()
        if any(stem_lower.endswith(sfx) for sfx in SKIP_SUFFIXES):
            continue
        all_images.append(entry)

    # Sort IDs longest-first so more specific IDs are checked first
    patterns: List[Tuple[str, re.Pattern[str]]] = [
        (
            sid,
            re.compile(
                r"(?:^|[_x×])" + re.escape(sid) + r"(?:_attempt(\d+))?\.(?:png|jpg|jpeg|webp)$",
                re.IGNORECASE,
            ),
        )
        for sid in sorted(sample_ids, key=len, reverse=True)
    ]

    matches: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)
    for img_path in all_images:
        fname = img_path.name
        for sid, pat in patterns:
            m = pat.search(fname)
            if m:
                att_str = m.group(1)
                attempt = int(att_str) if att_str is not None else 1
                matches[sid].append((attempt, img_path))
                break

    for sid in list(matches.keys()):
        matches[sid].sort(key=lambda item: (item[0], item[1].name))
    return matches


def load_predictions_from_jsonl(
    jsonl_path: Path,
) -> Dict[str, List[Tuple[int, Path]]]:
    """Load predictions from a JSONL manifest with ``id``, ``image_path``, optional ``attempt``."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Predictions JSONL not found: {jsonl_path}")

    matches: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)
    base_dir = jsonl_path.parent
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = str(rec["id"])
            img_p = Path(rec["image_path"])
            if not img_p.is_absolute() and not img_p.exists():
                candidate = base_dir / img_p
                if candidate.exists():
                    img_p = candidate
            attempt = int(rec.get("attempt", len(matches[sid]) + 1))
            matches[sid].append((attempt, img_p))

    for sid in list(matches.keys()):
        matches[sid].sort(key=lambda item: (item[0], item[1].name))
    return matches


def summarize_records(
    records: Sequence[Dict[str, Any]], pass_k: int
) -> Dict[str, Any]:
    """Aggregate attempt-level records into Pass@1, Pass@K, and mean metrics."""
    if not records:
        return {
            "num_samples": 0,
            "num_attempts": 0,
            "gt_cell_coverage": 0.0,
            "background_violation": 0.0,
            "pred_violation": 0.0,
            "pass_score": 0.0,
            "mean_exact_match": 0.0,
            "valid_queens": 0.0,
            "mse_inside": 0.0,
            "mse_outside": 0.0,
            "mse_solution": 0.0,
            "pass_at_1": 0.0,
            f"pass_at_{pass_k}": 0.0,
        }

    by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_sample[str(rec["id"])].append(rec)

    pass1_vals: List[float] = []
    passk_vals: List[float] = []
    for sid, attempts in by_sample.items():
        attempts_sorted = sorted(attempts, key=lambda r: int(r["attempt"]))
        first_k = attempts_sorted[:pass_k]
        pass1_vals.append(1.0 if attempts_sorted[0]["exact_match"] >= 1.0 else 0.0)
        passk_vals.append(
            1.0 if any(a["exact_match"] >= 1.0 for a in first_k) else 0.0
        )

    def _mean(key: str) -> float:
        return float(np.mean([float(r[key]) for r in records]))

    return {
        "num_samples": len(by_sample),
        "num_attempts": len(records),
        "gt_cell_coverage": _mean("gt_cell_coverage"),
        "background_violation": _mean("background_violation"),
        "pred_violation": _mean("pred_violation"),
        "pass_score": _mean("pass_score"),
        "mean_exact_match": _mean("exact_match"),
        "valid_queens": _mean("valid_queens"),
        "mse_inside": _mean("mse_inside"),
        "mse_outside": _mean("mse_outside"),
        "mse_solution": _mean("mse_solution"),
        "pass_at_1": float(np.mean(pass1_vals)),
        f"pass_at_{pass_k}": float(np.mean(passk_vals)),
    }


def format_summary_table(
    overall: Dict[str, Any],
    by_size: Dict[str, Dict[str, Any]],
    pass_k: int,
) -> str:
    """Format an ASCII summary table of overall and per-scale metrics."""
    pk_key = f"pass_at_{pass_k}"
    header = (
        f"{'Scale':<8} {'Samples':>7} {'Att':>5} "
        f"{'Cov%':>7} {'BgV%':>7} {'PrdV%':>7} "
        f"{'MSEIn%':>7} {'MSEOut%':>8} {'MSEAll%':>8} "
        f"{'Pass@1%':>8} {f'Pass@{pass_k}%':>8} {'Valid%':>7}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]

    def _row(label: str, s: Dict[str, Any]) -> str:
        return (
            f"{label:<8} {s['num_samples']:>7d} {s['num_attempts']:>5d} "
            f"{s['gt_cell_coverage']*100:>7.2f} {s['background_violation']*100:>7.2f} "
            f"{s['pred_violation']*100:>7.2f} "
            f"{s['mse_inside']*100:>7.2f} {s['mse_outside']*100:>8.2f} "
            f"{s['mse_solution']*100:>8.2f} "
            f"{s['pass_at_1']*100:>8.2f} {s[pk_key]*100:>8.2f} "
            f"{s['valid_queens']*100:>7.2f}"
        )

    def _size_sort_key(k: str) -> Tuple[int, str]:
        m = re.match(r"^(\d+)x", k)
        return (int(m.group(1)) if m else 9999, k)

    for size_key in sorted(by_size.keys(), key=_size_sort_key):
        lines.append(_row(size_key, by_size[size_key]))
    lines.append(sep)
    lines.append(_row("Overall", overall))
    lines.append(sep)
    return "\n".join(lines)


def evaluate_queen_directory(
    dataset_path: str,
    split: str = "test",
    image_dir: Optional[str] = None,
    predictions_jsonl: Optional[str] = None,
    pass_k: int = 5,
    save_vis_dir: Optional[str] = None,
    dark_threshold: int = DEFAULT_DARK_THRESHOLD,
    min_contrast: float = DEFAULT_MIN_CONTRAST,
    min_dark_ratio: float = DEFAULT_MIN_DARK_RATIO,
    border_margin_ratio: float = DEFAULT_BORDER_MARGIN_RATIO,
) -> Dict[str, Any]:
    """Run full offline evaluation and return structured results dictionary."""
    if bool(image_dir) == bool(predictions_jsonl):
        raise ValueError("Specify exactly one of --image_dir or --predictions_jsonl.")

    parquet_path = resolve_parquet_path(dataset_path, split=split)
    df = pd.read_parquet(parquet_path)

    rows_by_id: Dict[str, Dict[str, Any]] = {}
    sample_ids: List[str] = []
    for idx, row in df.iterrows():
        sid = str(row.get("id", f"queen_{idx}"))
        rows_by_id[sid] = row.to_dict()
        sample_ids.append(sid)

    if image_dir is not None:
        pred_map = discover_predictions_from_dir(Path(image_dir), sample_ids)
    else:
        assert predictions_jsonl is not None
        pred_map = load_predictions_from_jsonl(Path(predictions_jsonl))

    vis_dir_path = Path(save_vis_dir) if save_vis_dir else None
    if vis_dir_path is not None:
        vis_dir_path.mkdir(parents=True, exist_ok=True)

    missing_ids: List[str] = []
    sample_records: List[Dict[str, Any]] = []
    records_by_size: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for sid in sample_ids:
        attempts = pred_map.get(sid, [])
        if not attempts:
            missing_ids.append(sid)
            continue
        meta_entry = rows_by_id[sid]
        n = extract_queen_grid_size(meta_entry)
        size_key = f"{n}x{n}" if n is not None else "unknown"

        for attempt_idx, img_path in attempts:
            res = evaluate_queen_sample(
                img_path,
                meta_entry,
                dark_threshold=dark_threshold,
                min_contrast=min_contrast,
                min_dark_ratio=min_dark_ratio,
                border_margin_ratio=border_margin_ratio,
                return_vis=(vis_dir_path is not None),
            )
            if vis_dir_path is not None and "vis_rgb" in res:
                vis_out = vis_dir_path / f"{size_key}_{sid}_attempt{attempt_idx:03d}_vis.png"
                Image.fromarray(res["vis_rgb"]).save(vis_out)

            rec = {
                "id": sid,
                "attempt": int(attempt_idx),
                "n": int(res["n"]),
                "size": size_key,
                "image_path": str(img_path),
                "gt_cell_coverage": float(res["gt_cell_coverage"]),
                "background_violation": float(res["background_violation"]),
                "pred_violation": float(res["pred_violation"]),
                "pass_score": float(res["pass_score"]),
                "exact_match": float(res["exact_match"]),
                "valid_queens": float(res["valid_queens"]),
                "mse_inside": float(res["mse_inside"]),
                "mse_outside": float(res["mse_outside"]),
                "mse_solution": float(res["mse_solution"]),
                "num_pred_queens": int(res["num_pred_queens"]),
                "num_gt_queens": int(res["num_gt_queens"]),
                "pred_queens": res["pred_queens"],
                "gt_queens": res["gt_queens"],
                "constraints": res["constraints"],
            }
            sample_records.append(rec)
            records_by_size[size_key].append(rec)

    overall = summarize_records(sample_records, pass_k=pass_k)
    by_size = {
        sk: summarize_records(recs, pass_k=pass_k)
        for sk, recs in records_by_size.items()
    }

    return {
        "config": {
            "dataset_path": str(parquet_path),
            "split": split,
            "image_dir": str(image_dir) if image_dir else None,
            "predictions_jsonl": str(predictions_jsonl) if predictions_jsonl else None,
            "pass_k": pass_k,
            "dark_threshold": dark_threshold,
            "min_contrast": min_contrast,
            "min_dark_ratio": min_dark_ratio,
            "border_margin_ratio": border_margin_ratio,
        },
        "total_dataset_samples": len(sample_ids),
        "missing_samples": len(missing_ids),
        "missing_sample_ids": missing_ids,
        "overall": overall,
        "by_size": by_size,
        "samples": sample_records,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone automatic grader for AMAZE Queens puzzle predictions."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="Path to a Queens .parquet file or directory containing queen_dataset_{split}.parquet / maze_dataset_{split}.parquet.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split when --dataset_path is a directory (default: test).",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory containing generated prediction images.",
    )
    source_group.add_argument(
        "--predictions_jsonl",
        type=str,
        default=None,
        help="JSONL manifest where each line has {'id', 'image_path', optional 'attempt'}.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save full evaluation results JSON.",
    )
    parser.add_argument(
        "--save_vis_dir",
        type=str,
        default=None,
        help="Optional directory to save yellow/red cell-highlight visualization PNGs.",
    )
    parser.add_argument(
        "--pass_k",
        type=int,
        default=5,
        help="K for Pass@K aggregation (default: 5).",
    )
    parser.add_argument(
        "--dark_threshold",
        type=int,
        default=DEFAULT_DARK_THRESHOLD,
        help=f"Grayscale threshold for dark queen pixels (default: {DEFAULT_DARK_THRESHOLD}).",
    )
    parser.add_argument(
        "--min_contrast",
        type=float,
        default=DEFAULT_MIN_CONTRAST,
        help=f"Minimum bg_p90 - dark_median contrast per cell (default: {DEFAULT_MIN_CONTRAST}).",
    )
    parser.add_argument(
        "--min_dark_ratio",
        type=float,
        default=DEFAULT_MIN_DARK_RATIO,
        help=f"Minimum dark pixel fraction inside eroded cell interior (default: {DEFAULT_MIN_DARK_RATIO}).",
    )
    parser.add_argument(
        "--border_margin_ratio",
        type=float,
        default=DEFAULT_BORDER_MARGIN_RATIO,
        help=f"Cell boundary erosion margin as a fraction of cell size (default: {DEFAULT_BORDER_MARGIN_RATIO}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    results = evaluate_queen_directory(
        dataset_path=args.dataset_path,
        split=args.split,
        image_dir=args.image_dir,
        predictions_jsonl=args.predictions_jsonl,
        pass_k=args.pass_k,
        save_vis_dir=args.save_vis_dir,
        dark_threshold=args.dark_threshold,
        min_contrast=args.min_contrast,
        min_dark_ratio=args.min_dark_ratio,
        border_margin_ratio=args.border_margin_ratio,
    )

    if results["missing_samples"] > 0:
        print(
            f"Warning: {results['missing_samples']}/{results['total_dataset_samples']} "
            f"dataset samples had no matching prediction images."
        )

    print(
        format_summary_table(
            results["overall"], results["by_size"], pass_k=args.pass_k
        )
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
