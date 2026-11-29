"""层级网格维护器：把“网格约定”固化成可执行检查。

只做核对、不改数据。所有检查都从真实层级对象与真实求值结果出发，不用
固定数值或文件存在性冒充。输出机器可读的 JSON 与可读文本，任一硬性检查
失败则进程返回非零，禁止伪报成功。

用法
----
    python scripts/amr_maintainer.py --all-samples
    python scripts/amr_maintainer.py --sample nested_center_trig
    python scripts/amr_maintainer.py --all-samples --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "amrfield"))

import numpy as np

from amrfield.builder import build_layout
from amrfield.config import (build_from_config, load_sample, sample_paths)
from amrfield.diagnostics import (coverage_summary, overlap_convention,
                                  seam_quantities)
from amrfield.fields import Semantics
from amrfield.hierarchy import Hierarchy

# 约定容差：接缝在解析同场重采样下应到机器精度；这里留出数值余量。
SEAM_TOL = 1e-9
# 体积权重原子积分与叶子积分的相对/绝对一致性阈值。
VOLUME_RTOL = 1e-9
# 零积分场（如 trig 全域积分为 0）下，用全域积分的量级作为绝对阈值基准。
VOLUME_ATOL_FLOOR = 1e-9


def _rel_close(a: float, b: float, tol: float = VOLUME_RTOL,
               floor: float = 0.0) -> bool:
    scale = max(abs(a), abs(b), floor)
    return abs(a - b) <= tol * max(scale, 1e-30)


def _field_scale(hier: Hierarchy) -> float:
    """用场值量级给出积分绝对阈值基准（零积分场不至于误伤）。"""
    mags = []
    for b in hier.blocks.values():
        arr = np.asarray(b.data)
        if arr.size:
            mags.append(float(np.max(np.abs(arr))))
    if not mags:
        return VOLUME_ATOL_FLOOR
    vol = float(np.prod(np.asarray(hier.domain.extent)))
    return max(max(mags) * vol, VOLUME_ATOL_FLOOR)


def check_hierarchy(hier: Hierarchy, findings) -> dict:
    """对单个已构造层级做全部约定检查，返回结构化结果。"""
    blocks = list(hier.blocks.values())
    dom = hier.domain
    integ = hier.integrate()
    atom_integral = float(sum(lc.integral for lc in hier.leaf_partition()))
    eff = hier.effective_coverage()
    cls = hier.output_classification()
    seam = seam_quantities(dom, blocks, hier.semantics, tolerance=SEAM_TOL)
    seam_eval = hier.seam_error()
    conv = overlap_convention(dom, blocks)
    cov = coverage_summary(dom, blocks)

    hard_errors = [f.format() for f in findings
                   if getattr(f.severity, "value", "") == "error"]
    warnings = [f.format() for f in findings
                if getattr(f.severity, "value", "") == "warning"]
    scale = _field_scale(hier)

    checks = {
        # 体积权重原子划分的积分必须与叶子基准一致（防止粗块重复累加）
        "volume_weight_integral_matches_leaf": _rel_close(
            atom_integral, integ["leaf"], floor=scale),
        # 保守策略的重构积分必须落在叶子基准上（不是别名，逐单元重构）
        "blend_integral_matches_leaf": (
            hier.policy != "conservative"
            or _rel_close(integ["blend"], integ["leaf"], floor=scale)),
        # 重复计数的朴素求和应不低于叶子（无细化时两者相等）
        "naive_not_below_leaf": (
            integ["naive_sum"] >= integ["leaf"] - SEAM_TOL * scale),
        # 接缝数值差与层级求值两条路径应一致
        "seam_paths_agree": (
            seam["seam_pairs"] == seam_eval.get("seam_pairs", 0)
            and abs(seam["seam_rms"]
                    - float(seam_eval.get("seam_rms", 0.0)))
            <= SEAM_TOL * scale),
        # 有效覆盖率：体积与探测点两种度量都应能解释（同一层级）
        "coverage_consistent": (
            eff["total_atoms"] > 0
            and 0.0 <= eff["volume_fraction"] <= 1.0
            and 0.0 <= eff["point_fraction"] <= 1.0),
        # 幽灵不得计入有效样本
        "ghost_excluded": (
            cls["ghost_cells"] == 0
            or hier.effective_sample_count()["ghost_dof_excluded"] ==
            cls["ghost_cells"]),
        # 父块占位与真采样应能区分；两者只在存在细化时同时出现
        "placeholder_vs_true_separable": (
            (cls["parent_placeholders"] == 0 and conv["fine_blocks"] == 0)
            or (cls["parent_placeholders"] > 0 and conv["fine_blocks"] > 0)),
        # 细粗层重叠符合嵌套约定
        "overlap_convention_ok": conv["convention_ok"],
        # 结构诊断无硬错误（故障样例允许，但会被如实标记）
        "no_structural_errors": not hard_errors,
    }
    if hier.policy == "conservative":
        # 保守混合的逐点值与逐单元积分都必须可复现：抽样核对
        rng = np.random.default_rng(7)
        o = np.asarray(dom.origin)
        e = np.asarray(dom.extent)
        pts = o + rng.random((512, dom.ndim)) * e
        vals = hier.evaluate(pts)
        checks["conservative_values_finite_on_cover"] = bool(
            np.isfinite(vals).mean() >= eff["point_fraction"] - 1e-9)
    else:
        checks["conservative_values_finite_on_cover"] = True

    ok = bool(hard_errors == [] and all(checks.values()))
    return {
        "ok": ok,
        "checks": checks,
        "hard_errors": hard_errors,
        "warnings": warnings,
        "integral": {k: float(v) for k, v in integ.items()},
        "atom_integral": atom_integral,
        "seam": seam,
        "seam_eval": {k: float(v) if isinstance(v, (int, float)) else v
                      for k, v in seam_eval.items()},
        "effective_coverage": eff,
        "classification": cls,
        "overlap_convention": conv,
        "coverage": cov,
    }


def check_sample(name: str) -> dict:
    cfg = load_sample(name)
    hier, findings = build_from_config(cfg)
    result = check_hierarchy(hier, findings)
    result["sample"] = name
    result["config"] = {
        "layout": cfg.layout,
        "field": cfg.field_name,
        "semantics": cfg.semantics.value,
        "policy": cfg.policy,
        "ghost": cfg.ghost,
        "expect_codes": list(cfg.expect_codes),
    }
    # 故障样例：以“确实报告了预期错误码”为通过条件，禁止伪报成功
    if cfg.expect_codes:
        observed = {f.code for f in findings}
        missing = sorted(set(cfg.expect_codes) - observed)
        result["checks"]["expected_faults_reported"] = not missing
        result["missing_expected"] = missing
        result["ok"] = bool(not missing)
    if cfg.expect_convention_ok is not None:
        got = result["overlap_convention"]["convention_ok"]
        result["checks"]["expected_convention_matches"] = (
            got == cfg.expect_convention_ok)
        result["ok"] = bool(result["ok"]
                            and got == cfg.expect_convention_ok)
    return result


def check_builtin_layout(name: str) -> dict:
    """内置布局也走同一检查，确保视窗可选布局不脱离维护器覆盖。"""
    from amrfield.config import GaussianField, Domain
    dom = Domain.square(base=8)
    field = GaussianField(2, center=0.5, sigma=0.2)
    hier, findings = build_layout(name, field, dom,
                                  Semantics.CELL_AVERAGE, policy="fine_cover")
    result = check_hierarchy(hier, findings)
    result["sample"] = f"builtin:{name}"
    return result


def _print_report(results: list[dict]) -> None:
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"[{status}] {r['sample']}")
        for k, v in r["checks"].items():
            print(f"    {'ok ' if v else 'BAD'} {k}")
        for e in r["hard_errors"]:
            print(f"    ! {e}")
        c = r["effective_coverage"]
        print(f"    有效覆盖率 volume={c['volume_fraction']:.4f} "
              f"point={c['point_fraction']:.4f}")
        s = r["seam"]
        print(f"    接缝 pairs={s['seam_pairs']} rms={s['seam_rms']:.3e} "
              f"max={s['seam_max_abs']:.3e}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="层级网格约定维护器")
    parser.add_argument("--sample", action="append", default=[],
                        help="样例名（可重复）；默认全部内置样例")
    parser.add_argument("--all-samples", action="store_true")
    parser.add_argument("--json", default=None, help="写出机器可读结果")
    args = parser.parse_args(argv)

    if args.sample and not args.all_samples:
        names = args.sample
    else:
        names = sorted(sample_paths())
    if not names:
        print("未找到任何样例配置", file=sys.stderr)
        return 2

    results = [check_sample(n) for n in names]
    _print_report(results)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
        print(f"结果已写入 {args.json}")
    failed = [r["sample"] for r in results if not r["ok"]]
    if failed:
        print(f"维护检查失败: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
