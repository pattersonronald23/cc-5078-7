"""细粗层重叠约定检查：区分“父块占位”与“真采样”。

在同一物理空间里，粗父块与细块重叠是 AMR 的正常形态，但必须满足：
- 细块完整嵌套在粗父块内（2:1 层级）；
- 重叠区由细块真采样给出，粗父块对应单元只是占位，不得重复累加；
- 同级块之间不得重叠（否则有效值有歧义，只能仲裁不能伪报“无问题”）。

本工具不依赖输入块顺序：同一组块以两种顺序载入，分类、积分与求值必须
一致。输出可供维护器与文档引用的结构化证据。

用法
----
    python scripts/check_overlap.py
    python scripts/check_overlap.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from amrfield.config import (BlockSpec, HierarchyConfig, build_from_config,
                             load_sample)
from amrfield.fields import Semantics
from amrfield.geometry import Domain
from amrfield.diagnostics import overlap_convention


def _fresh_order(cfg: HierarchyConfig, order: list[int]) -> HierarchyConfig:
    """把同一组块按 order 重排，得到仅顺序不同的配置。"""
    blocks = tuple(cfg.blocks[i] for i in order)
    return HierarchyConfig(
        name=cfg.name, domain=cfg.domain, field_name=cfg.field_name,
        semantics=cfg.semantics, policy=cfg.policy, ghost=cfg.ghost,
        resolution=cfg.resolution, layout=None, blocks=blocks,
        field_kwargs=cfg.field_kwargs)


def compare_orders(cfg: HierarchyConfig) -> dict:
    """分别以正序与逆序载入同一组块，核对结果与顺序无关。"""
    n = len(cfg.blocks)
    orders = {"forward": list(range(n)), "reverse": list(range(n - 1, -1, -1))}
    runs = {}
    for label, order in orders.items():
        h, findings = build_from_config(_fresh_order(cfg, order))
        cls = h.output_classification()
        parts = h.leaf_partition()
        domains = np.asarray(h.domain.extent)
        o = np.asarray(h.domain.origin)
        rng = np.random.default_rng(2024)
        pts = o + rng.random((1024, h.domain.ndim)) * domains
        vals = h.evaluate(pts)
        runs[label] = {
            "classification": cls,
            "integral_leaf": float(h.integrate()["leaf"]),
            "atom_integral": float(sum(p.integral for p in parts)),
            "atom_count": len(parts),
            "provenance_ids": sorted({p.block_id for p in
                                     h.leaf_partition()}),
            "codes": sorted({f.code for f in findings}),
            "value_checksum": float(np.nansum(vals)),
            "nan_fraction": float(np.mean(~np.isfinite(vals))),
            "convention": overlap_convention(
                h.domain, list(h.blocks.values())),
        }
    fwd, rev = runs["forward"], runs["reverse"]
    same = {
        "classification": fwd["classification"] == rev["classification"],
        "integral_leaf": bool(np.isclose(fwd["integral_leaf"],
                                         rev["integral_leaf"])),
        "atom_integral": bool(np.isclose(fwd["atom_integral"],
                                         rev["atom_integral"])),
        "atom_count": fwd["atom_count"] == rev["atom_count"],
        "provenance_ids": fwd["provenance_ids"] == rev["provenance_ids"],
        "codes": fwd["codes"] == rev["codes"],
        "value_checksum": bool(np.isclose(fwd["value_checksum"],
                                          rev["value_checksum"])),
    }
    return {"sample": cfg.name, "order_independent": all(same.values()),
            "same": same, "runs": runs}


def _synthetic_layered() -> HierarchyConfig:
    """构造一个父块+细块的干净层级，核对占位与真采样分类。"""
    dom = Domain.square(base=8)
    blocks = (
        BlockSpec(0, (0, 0), (8, 8), "root"),
        BlockSpec(1, (2, 2), (8, 8), "fine-center"),
    )
    return HierarchyConfig(
        name="synthetic_layered", domain=dom, field_name="quadratic",
        semantics=Semantics.CELL_AVERAGE, ghost=1, blocks=blocks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="细粗层重叠约定检查")
    parser.add_argument("--sample", action="append", default=[])
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    cfgs = []
    cfgs.append(_synthetic_layered())
    for name in ("overlap_blocks_a_first", "overlap_blocks_b_first"):
        try:
            cfgs.append(load_sample(name))
        except Exception:
            pass
    for name in args.sample:
        cfgs.append(load_sample(name))

    reports = [compare_orders(c) for c in cfgs]
    for r in reports:
        tag = "PASS" if r["order_independent"] else "FAIL"
        print(f"[{tag}] {r['sample']}: order_independent="
              f"{r['order_independent']}")
        f = r["runs"]["forward"]
        print(f"    分类: 真采样={f['classification']['true_samples']} "
              f"父块占位={f['classification']['parent_placeholders']} "
              f"幽灵={f['classification']['ghost_cells']}")
        print(f"    积分: leaf={f['integral_leaf']:.12g} "
              f"atom={f['atom_integral']:.12g} 原子数={f['atom_count']}")
        print(f"    诊断码: {f['codes']}  "
              f"约定: {f['convention']['convention_ok']}")
        if not r["order_independent"]:
            bad = [k for k, v in r["same"].items() if not v]
            print(f"    顺序相关项: {bad}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(reports, fh, ensure_ascii=False, indent=2)
        print(f"结果已写入 {args.json}")
    return 0 if all(r["order_independent"] for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
