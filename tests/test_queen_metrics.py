"""Comprehensive unit and integration tests for infer/queen_metrics.py and infer/eval_queen.py."""

from __future__ import annotations

import base64
import io
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
QUEEN_GEN_DIR = REPO_ROOT / "queen-generator"
if str(QUEEN_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(QUEEN_GEN_DIR))

import generate_queens_puzzle as gqp
from convert_queen_to_parquet import load_cell_map_as_rgb, to_png_base64
from infer.eval_queen import (
    discover_predictions_from_dir,
    evaluate_queen_directory,
    main as eval_queen_main,
)
from infer.queen_metrics import (
    QueenRewardFunction,
    check_queen_constraints,
    create_queen_reward_function,
    decode_queen_cell_map,
    detect_queen_cells,
    evaluate_queen_sample,
    extract_queen_grid_size,
    is_queen_dataset_path,
    is_queen_metadata,
    queen_metric,
    render_queen_eval_visualization,
)


def _make_synthetic_sample(
    tmp_path: Path, n: int, seed: int = 0, cell_size: int = 64
) -> Tuple[gqp.Level, Dict]:
    rng = random.Random(seed)
    level = gqp.generate_unique_level(n, rng, max_attempts=2000)

    puzzle_path = tmp_path / f"puzzle_{n}_{seed}.png"
    gt_path = tmp_path / f"gt_{n}_{seed}.png"
    json_path = tmp_path / f"level_{n}_{seed}.json"
    cmap_path = tmp_path / f"cmap_{n}_{seed}.pgm"

    gqp.draw_level(level, puzzle_path, show_queens=False, cell_size=cell_size)
    gqp.draw_level(level, gt_path, show_queens=True, cell_size=cell_size)
    gqp.save_level_json(level, json_path, cell_size=cell_size, queen_radius=None)
    gqp.save_cell_map(level, cmap_path, cell_size=cell_size)

    orig_img = Image.open(puzzle_path).convert("RGB")
    sol_img = Image.open(gt_path).convert("RGB")
    cell_map_img = load_cell_map_as_rgb(cmap_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))

    metadata_entry = {
        "id": f"level_{n}_{seed:04d}",
        "original_img": orig_img,
        "m_original_img": orig_img,
        "sol_img": sol_img,
        "cell_map": cell_map_img,
        "sample_json": json.dumps(meta),
        "n": n,
        "width": meta["width"],
        "height": meta["height"],
    }
    return level, metadata_entry


def _draw_custom_queens(
    base_img: Image.Image,
    coords: List[Tuple[int, int]],
    cell_size: int = 64,
    fill: Tuple[int, int, int] = (15, 15, 15),
    radius: int = 16,
    outline: Tuple[int, int, int] = (250, 250, 250),
) -> Image.Image:
    img = base_img.copy()
    draw = ImageDraw.Draw(img)
    for r, c in coords:
        cx = c * cell_size + cell_size // 2
        cy = r * cell_size + cell_size // 2
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=fill,
            outline=outline,
            width=2,
        )
    return img


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8, 9, 10])
def test_synthetic_gt_and_unsolved_across_scales(tmp_path: Path, n: int):
    level, meta = _make_synthetic_sample(tmp_path, n=n, seed=100 + n)

    # 1. Ground truth solved board
    res_gt = evaluate_queen_sample(meta["sol_img"], meta)
    assert res_gt["gt_cell_coverage"] == pytest.approx(1.0)
    assert res_gt["background_violation"] == pytest.approx(0.0)
    assert res_gt["pred_violation"] == pytest.approx(0.0)
    assert res_gt["pass_score"] == pytest.approx(1.0)
    assert res_gt["exact_match"] == pytest.approx(1.0)
    assert res_gt["valid_queens"] == pytest.approx(1.0)
    assert res_gt["mse_inside"] == pytest.approx(0.0, abs=1e-7)
    assert res_gt["mse_outside"] == pytest.approx(0.0, abs=1e-7)
    assert res_gt["mse_solution"] == pytest.approx(0.0, abs=1e-7)

    # 2. Unsolved board (0 queens drawn)
    res_orig = evaluate_queen_sample(meta["original_img"], meta)
    assert res_orig["gt_cell_coverage"] == pytest.approx(0.0)
    assert res_orig["background_violation"] == pytest.approx(0.0)
    assert res_orig["pred_violation"] == pytest.approx(0.0)
    assert res_orig["pass_score"] == pytest.approx(0.0)
    assert res_orig["exact_match"] == pytest.approx(0.0)
    assert res_orig["valid_queens"] == pytest.approx(0.0)
    assert res_orig["mse_outside"] == pytest.approx(0.0, abs=1e-7)
    assert 0.05 < res_orig["mse_inside"] < 0.15


def test_partial_extra_and_cell_zero_cases(tmp_path: Path):
    # Find a 5x5 level that has a queen at (0, 0) (cell_id == 0)
    level_zero = None
    meta_zero = None
    for seed in range(200):
        lvl, m = _make_synthetic_sample(tmp_path, n=5, seed=seed)
        if (0, 0) in lvl.queens:
            level_zero, meta_zero = lvl, m
            break
    assert level_zero is not None and meta_zero is not None

    n = 5
    # Verify cell_id == 0 is never discarded
    res_gt = evaluate_queen_sample(meta_zero["sol_img"], meta_zero)
    assert [0, 0] in res_gt["pred_queens"]
    assert res_gt["exact_match"] == 1.0

    # Missing 1 queen (drop (0, 0))
    partial_coords = [q for q in level_zero.queens if q != (0, 0)]
    partial_img = _draw_custom_queens(meta_zero["original_img"], partial_coords)
    res_partial = evaluate_queen_sample(partial_img, meta_zero)
    assert res_partial["gt_cell_coverage"] == pytest.approx((n - 1) / n)
    assert res_partial["background_violation"] == pytest.approx(0.0)
    assert res_partial["pred_violation"] == pytest.approx(0.0)
    assert res_partial["exact_match"] == 0.0
    assert res_partial["valid_queens"] == 0.0

    # Full GT + 1 extra spurious queen -> MUST NOT PASS!
    gt_set = set(level_zero.queens)
    extra_cell = next((r, c) for r in range(n) for c in range(n) if (r, c) not in gt_set)
    extra_img = _draw_custom_queens(meta_zero["sol_img"], [extra_cell])
    res_extra = evaluate_queen_sample(extra_img, meta_zero)
    assert res_extra["gt_cell_coverage"] == pytest.approx(1.0)
    assert res_extra["background_violation"] == pytest.approx(1.0 / (n * n - n))
    assert res_extra["pred_violation"] == pytest.approx(1.0 / (n + 1))
    assert res_extra["pass_score"] < 1.0
    assert res_extra["exact_match"] == 0.0
    assert res_extra["valid_queens"] == 0.0


def test_degradations_adversarial_and_charcoal(tmp_path: Path):
    level, meta = _make_synthetic_sample(tmp_path, n=6, seed=42)
    sol_pil: Image.Image = meta["sol_img"]
    orig_pil: Image.Image = meta["original_img"]

    # 1. Resize to 1024x1024 + JPEG Q=75 + resize back
    buf = io.BytesIO()
    sol_pil.resize((1024, 1024), Image.BICUBIC).save(buf, format="JPEG", quality=75)
    buf.seek(0)
    jpeg_img = Image.open(buf).convert("RGB")
    res_jpeg = evaluate_queen_sample(jpeg_img, meta)
    assert res_jpeg["exact_match"] == 1.0
    assert res_jpeg["valid_queens"] == 1.0

    # 2. Spatial jitter (+3px, +3px)
    shifted = np.roll(np.roll(np.array(sol_pil), 3, axis=0), 3, axis=1)
    res_shift = evaluate_queen_sample(shifted, meta)
    assert res_shift["exact_match"] == 1.0

    # 3. Charcoal dark circles RGB=(70, 70, 70) -> accepted
    charcoal_img = _draw_custom_queens(orig_pil, level.queens, fill=(70, 70, 70))
    res_charcoal = evaluate_queen_sample(charcoal_img, meta)
    assert res_charcoal["exact_match"] == 1.0

    # 4. Faint ghost circles (gray ~135) -> rejected
    ghost_img = _draw_custom_queens(
        orig_pil, level.queens, fill=(135, 135, 135), outline=(135, 135, 135)
    )
    res_ghost = evaluate_queen_sample(ghost_img, meta)
    assert res_ghost["num_pred_queens"] == 0
    assert res_ghost["exact_match"] == 0.0

    # 5. All-black, all-white, and scattered 1px noise -> rejected
    for bad_arr in [
        np.zeros_like(np.array(sol_pil)),
        np.full_like(np.array(sol_pil), 255),
    ]:
        res_bad = evaluate_queen_sample(bad_arr, meta)
        assert res_bad["num_pred_queens"] == 0
        assert res_bad["exact_match"] == 0.0

    rng = np.random.default_rng(7)
    noisy = np.array(orig_pil).copy()
    mask_1px = rng.random(noisy.shape[:2]) < 0.01
    noisy[mask_1px] = 0
    res_noisy = evaluate_queen_sample(noisy, meta)
    assert res_noisy["num_pred_queens"] == 0
    assert res_noisy["exact_match"] == 0.0


def test_check_queen_constraints():
    # Valid 4x4 solution: (0,1), (1,3), (2,0), (3,2)
    regions = [
        [0, 0, 1, 1],
        [0, 1, 1, 1],
        [2, 2, 3, 3],
        [2, 3, 3, 3],
    ]
    valid_cells = {0 * 4 + 1, 1 * 4 + 3, 2 * 4 + 0, 3 * 4 + 2}
    c_ok = check_queen_constraints(valid_cells, n=4, regions=regions)
    assert c_ok["all_valid"] is True

    # Row conflict (two in row 0)
    c_row = check_queen_constraints({0 * 4 + 0, 0 * 4 + 2, 2 * 4 + 1, 3 * 4 + 3}, n=4, regions=regions)
    assert c_row["rows_ok"] is False and c_row["all_valid"] is False

    # Column conflict (two in col 1)
    c_col = check_queen_constraints({0 * 4 + 1, 1 * 4 + 3, 2 * 4 + 1, 3 * 4 + 2}, n=4, regions=regions)
    assert c_col["cols_ok"] is False and c_col["all_valid"] is False

    # Region conflict (two in region 1: (0,2) and (1,3), while also adjacent)
    c_reg = check_queen_constraints({0 * 4 + 2, 1 * 4 + 3, 2 * 4 + 0, 3 * 4 + 1}, n=4, regions=regions)
    assert c_reg["regions_ok"] is False and c_reg["non_adjacent_ok"] is False and c_reg["all_valid"] is False

    # Wrong count
    c_cnt = check_queen_constraints({0 * 4 + 1, 1 * 4 + 3, 2 * 4 + 0}, n=4, regions=regions)
    assert c_cnt["count_ok"] is False and c_cnt["all_valid"] is False


def test_batch_reward_interface_and_no_cwd_side_effects(tmp_path: Path, monkeypatch):
    work_dir = tmp_path / "clean_cwd"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    _, meta1 = _make_synthetic_sample(tmp_path, n=4, seed=1)
    _, meta2 = _make_synthetic_sample(tmp_path, n=5, seed=2)

    images = [meta1["sol_img"], meta2["original_img"]]
    prompts = ["p1", "p2"]
    metadatas = [meta1, meta2]

    fn_dict = create_queen_reward_function()
    rewards, rmeta = fn_dict(images, prompts, metadatas, only_strict=False)
    assert rewards["exact_match"].tolist() == [1.0, 0.0]
    assert rewards["gt_cell_coverage"].tolist() == [1.0, 0.0]
    assert rewards["background_violation"].tolist() == [0.0, 0.0]
    assert rewards["pass_score"].tolist() == [1.0, 0.0]
    assert rmeta["mean_exact_match"] == pytest.approx(0.5)

    fn_metric = queen_metric(device="cpu")
    scores, rdict = fn_metric(images, prompts, metadatas, only_strict=False)
    assert scores.tolist() == [1.0, 0.0]
    assert "valid_queens" in rdict

    # Also test torch.Tensor batch if torch is available
    try:
        import torch

        t1 = torch.from_numpy(np.array(meta1["sol_img"]).transpose(2, 0, 1)).float() / 255.0
        scores_t, rdict_t = fn_metric(t1.unsqueeze(0), ["p1"], [meta1], only_strict=False)
        assert scores_t[0] == pytest.approx(1.0)
        assert rdict_t["exact_match"][0] == pytest.approx(1.0)
    except ImportError:
        pass

    # Verify ZERO debug files written to CWD
    assert list(work_dir.iterdir()) == []


def test_eval_queen_cli_end_to_end(tmp_path: Path):
    # Build a small parquet with 2 samples (4x4 and 5x5) under queen_dataset_test.parquet
    ds_dir = tmp_path / "queen_ds"
    ds_dir.mkdir()
    _, m4 = _make_synthetic_sample(tmp_path, n=4, seed=11)
    _, m5 = _make_synthetic_sample(tmp_path, n=5, seed=12)

    rows = []
    for m in (m4, m5):
        rows.append(
            {
                "id": m["id"],
                "instruction": "Solve queens",
                "original_img": to_png_base64(m["original_img"]),
                "m_original_img": to_png_base64(m["m_original_img"]),
                "sol_img": to_png_base64(m["sol_img"]),
                "cell_map": to_png_base64(m["cell_map"]),
                "sample_json": m["sample_json"],
                "n": m["n"],
                "width": m["width"],
                "height": m["height"],
            }
        )
    pq_path = ds_dir / "queen_dataset_test.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    # Create generated image directory:
    # m4: attempt1 = unsolved (fail), attempt2 = GT (pass) -> Pass@1=0, Pass@5=1
    # m5: attempt1 = GT (pass), attempt2 = GT (pass) -> Pass@1=1, Pass@5=1
    # Also add _gt.png and _input.png files which MUST be skipped
    img_dir = tmp_path / "gen_imgs"
    img_dir.mkdir()
    m4["original_img"].save(img_dir / f"4x4_{m4['id']}_input.png")
    m4["sol_img"].save(img_dir / f"4x4_{m4['id']}_gt.png")
    m4["original_img"].save(img_dir / f"4x4_{m4['id']}_attempt001.png")
    m4["sol_img"].save(img_dir / f"4x4_{m4['id']}_attempt002.png")
    m5["sol_img"].save(img_dir / f"5×5_{m5['id']}_attempt001.jpg")
    m5["sol_img"].save(img_dir / f"5×5_{m5['id']}_attempt002.jpg")

    out_json = tmp_path / "out.json"
    vis_dir = tmp_path / "vis"
    eval_queen_main(
        [
            "--dataset_path",
            str(ds_dir),
            "--split",
            "test",
            "--image_dir",
            str(img_dir),
            "--output_json",
            str(out_json),
            "--save_vis_dir",
            str(vis_dir),
            "--pass_k",
            "5",
        ]
    )

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["missing_samples"] == 0
    assert data["overall"]["num_samples"] == 2
    assert data["overall"]["num_attempts"] == 4
    assert data["overall"]["pass_at_1"] == pytest.approx(0.5)
    assert data["overall"]["pass_at_5"] == pytest.approx(1.0)
    assert data["by_size"]["4x4"]["pass_at_1"] == pytest.approx(0.0)
    assert data["by_size"]["4x4"]["pass_at_5"] == pytest.approx(1.0)
    assert data["by_size"]["5x5"]["pass_at_1"] == pytest.approx(1.0)
    assert len(list(vis_dir.glob("*_vis.png"))) == 4

    # Also test --predictions_jsonl mode directly against the .parquet file
    jsonl_path = tmp_path / "preds.jsonl"
    jsonl_lines = [
        json.dumps({"id": m4["id"], "image_path": str(img_dir / f"4x4_{m4['id']}_attempt002.png"), "attempt": 1}),
        json.dumps({"id": m5["id"], "image_path": str(img_dir / f"5×5_{m5['id']}_attempt001.jpg"), "attempt": 1}),
    ]
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    res_jsonl = evaluate_queen_directory(
        dataset_path=str(pq_path),
        predictions_jsonl=str(jsonl_path),
        pass_k=5,
    )
    assert res_jsonl["overall"]["pass_at_1"] == pytest.approx(1.0)
    assert res_jsonl["overall"]["pass_at_5"] == pytest.approx(1.0)


def test_filename_discovery_no_prefix_collision(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    (img_dir / "4x4_level_4_0001_attempt001.png").write_bytes(b"x")
    (img_dir / "4x4_level_4_00010_attempt001.png").write_bytes(b"x")
    (img_dir / "4x4_level_4_0001_gt.png").write_bytes(b"x")
    (img_dir / "4x4_level_4_0001_input.png").write_bytes(b"x")

    matched = discover_predictions_from_dir(img_dir, ["level_4_0001", "level_4_00010"])
    assert len(matched["level_4_0001"]) == 1
    assert matched["level_4_0001"][0][1].name == "4x4_level_4_0001_attempt001.png"
    assert len(matched["level_4_00010"]) == 1
    assert matched["level_4_00010"][0][1].name == "4x4_level_4_00010_attempt001.png"
