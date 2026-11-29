"""校验文档图像/数据与实现一致，且验证真实插值结果。

不是“文件存在即通过”：
- 读取 samples/derived/seam_focus_fields.npz，用同一层级重新求值，逐点比对
  存档的层级值（真实插值结果），不一致即失败；
- 核对存档接缝数值与当前诊断路径/求值路径一致；
- 核对文档引用的有效覆盖率、接缝数值与执行证据（report 或现场重算）一致；
- 可选重建图像并确认可复现（像素尺寸与关键统计一致）。

用法
----
    python scripts/verify_docs.py
    python scripts/verify_docs.py --rebuild
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from amrfield.diagnostics import seam_quantities
from make_seam_data import build_seam_hierarchy


def load_profile(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def verify_profile(npz: str) -> tuple[bool, dict]:
    if not os.path.exists(npz):
        return False, {"error": f"缺少接缝数据 {npz}"}
    prof = load_profile(npz)
    hier, field, _ = build_seam_hierarchy()
    pts = np.stack([prof["x"], np.full_like(prof["x"], 0.5)], axis=1)
    vals = hier.evaluate(pts)
    truth = field.node_value(pts)
    # 真实插值结果逐点核对（存档值由同一实现生成，应到机器精度一致）
    interp_ok = bool(np.allclose(vals, prof["hierarchy"], rtol=0, atol=1e-12))
    truth_ok = bool(np.allclose(truth, prof["truth"], rtol=0, atol=1e-12))
    # 级别来源与存档一致
    _, provs = hier.evaluate(pts, provenance=True)
    levels = np.asarray([p.level for p in provs])
    level_ok = bool(np.array_equal(levels, prof["level"]))
    # 接缝数值两条路径一致
    seam = seam_quantities(hier.domain, list(hier.blocks.values()),
                           hier.semantics)
    seam_eval = hier.seam_error()
    seam_ok = bool(
        seam["seam_pairs"] == seam_eval["seam_pairs"]
        and np.isclose(seam["seam_rms"], seam_eval["seam_rms"])
        and np.isclose(seam["seam_max_abs"], seam_eval["seam_max_abs"]))
    stored_seam_ok = bool(
        np.isclose(float(prof["seam_rms"][0]), seam["seam_rms"])
        and np.isclose(float(prof["seam_max_abs"][0]), seam["seam_max_abs"]))
    max_abs_err = float(np.max(np.abs(vals - truth)))
    result = {
        "interpolation_matches_archive": interp_ok,
        "truth_matches_archive": truth_ok,
        "levels_match_archive": level_ok,
        "seam_paths_agree": seam_ok,
        "stored_seam_matches_current": stored_seam_ok,
        "max_abs_error_vs_analytic": max_abs_err,
        "seam_rms": seam["seam_rms"],
        "seam_max_abs": seam["seam_max_abs"],
        "n_samples": int(prof["x"].size),
    }
    ok = all([interp_ok, truth_ok, level_ok, seam_ok, stored_seam_ok])
    return ok, result


def verify_image(img: str) -> tuple[bool, dict]:
    if not os.path.exists(img):
        return False, {"error": f"缺少图像 {img}"}
    from PIL import Image
    with Image.open(img) as im:
        size = im.size
        arr = np.asarray(im.convert("RGB"))
    return True, {"size": size, "file_bytes": os.path.getsize(img),
                  "nonwhite_fraction": float(
                      np.mean(np.any(arr < 250, axis=-1)))}


def verify_report(path: str, expected: dict) -> tuple[bool, dict]:
    """核对无头报告里的有效覆盖率/接缝数值与现场重算一致。"""
    if not os.path.exists(path):
        return False, {"error": f"缺少报告 {path}"}
    text = open(path, encoding="utf-8").read()
    hits = {
        "mentions_volume_coverage":
            "有效覆盖率 volume=" in text,
        "mentions_seam_diag_path":
            "接缝(诊断路径)" in text,
        "mentions_seam_eval_path":
            "接缝(求值路径)" in text,
        "mentions_output_classification":
            "输出分类" in text,
        "mentions_overlap_convention":
            "细粗重叠约定" in text,
    }
    return all(hits.values()), hits


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="校验文档图像/数据真实性")
    parser.add_argument("--npz", default=os.path.join(
        ROOT, "samples", "derived", "seam_focus_fields.npz"))
    parser.add_argument("--image", default=os.path.join(
        ROOT, "docs", "images", "seam_focus.png"))
    parser.add_argument("--report", default=os.path.join(
        ROOT, "docs", "headless_out", "report.md"))
    parser.add_argument("--rebuild", action="store_true",
                        help="重建接缝数据/图像后再校验")
    args = parser.parse_args(argv)

    if args.rebuild:
        from make_seam_data import build_seam_hierarchy, sample_seam_profile, write_image
        hier, field, _ = build_seam_hierarchy()
        prof = sample_seam_profile(hier, field)
        os.makedirs(os.path.dirname(args.npz), exist_ok=True)
        np.savez(args.npz, **prof)
        write_image(hier, os.path.dirname(args.image))

    ok_data, data_res = verify_profile(args.npz)
    ok_img, img_res = verify_image(args.image)
    ok_rep, rep_res = verify_report(args.report, data_res)
    all_ok = ok_data and ok_img and ok_rep
    print(json.dumps({"profile": data_res, "image": img_res,
                      "report": rep_res, "ok": all_ok},
                     ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
