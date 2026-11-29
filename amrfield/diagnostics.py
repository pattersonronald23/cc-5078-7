"""层级网格结构诊断：所有问题显式报告，不靠数组顺序掩盖。

诊断项
------
- SAME_LEVEL_OVERLAP : 同级两个块的内部单元相交（有效值选择会有歧义，必须显式化）
- HOLE               : 域内存在任何级别都未覆盖的单元（数据空洞）
- OUT_OF_DOMAIN      : 块越出计算域
- MISALIGNED         : 块下界未落在级别网格/粗网格线上
- GHOST_SHAPE        : 幽灵数组形状与声明的 ghost_cells 不符
- NESTING_GAP        : 细块未嵌套在粗块覆盖区内（悬空细化）
- LEVEL_JUMP         : 相邻块级别差超过 1（违反 2:1 相邻约束）
- SEMANTICS_MISMATCH : 块数据形状与声明语义不符（构造时已拦，这里复核）
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .fields import Semantics
from .geometry import Domain, aligned_block, nested_under


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    message: str
    block_ids: tuple[int, ...] = ()
    detail: dict | None = None

    def format(self) -> str:
        tag = self.severity.value.upper()
        return f"[{tag}] {self.code}: {self.message}"


def _boxes_intersect(a_lo, a_hi, b_lo, b_hi) -> bool:
    return bool(np.all(a_lo < b_hi) and np.all(b_lo < a_hi))


def diagnose(domain: Domain, semantics: Semantics,
             blocks: list, *, check_level_jump: bool = True) -> list[Finding]:
    """对层级块集合做完整结构诊断，返回 Finding 列表（空列表表示结构干净）。"""
    findings: list[Finding] = []

    # 1) 单块合法性：对齐、越界、语义形状、幽灵形状
    for b in blocks:
        if not aligned_block(domain, b.level, b.lower, b.ncells):
            findings.append(Finding(
                "MISALIGNED", Severity.ERROR,
                f"块#{b.block_id} (level={b.level}) 未对齐网格或越界",
                (b.block_id,),
                {"lower": b.lower, "ncells": b.ncells}))
        expect = (tuple(n + 1 for n in b.ncells)
                  if semantics == Semantics.NODE else tuple(b.ncells))
        if b.data.shape != expect:
            findings.append(Finding(
                "SEMANTICS_MISMATCH", Severity.ERROR,
                f"块#{b.block_id} 数据形状 {b.data.shape}，语义期望 {expect}",
                (b.block_id,)))
        if b.ghost_cells > 0:
            g = b.ghost_cells
            expect_g = tuple(n + 2 * g + (1 if semantics == Semantics.NODE else 0)
                             for n in b.ncells)
            if b.ghost_data is None or b.ghost_data.shape != expect_g:
                findings.append(Finding(
                    "GHOST_SHAPE", Severity.ERROR,
                    f"块#{b.block_id} 幽灵形状应为 {expect_g}，"
                    f"实际 {None if b.ghost_data is None else b.ghost_data.shape}",
                    (b.block_id,)))

    # 2) 同级重叠：逐级别做全局单元盒相交（内部单元，不含幽灵）
    by_level: dict[int, list] = {}
    for b in blocks:
        by_level.setdefault(b.level, []).append(b)
    for lvl, group in by_level.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, c = group[i], group[j]
                a_lo = domain.cell_lower(lvl, a.lower)
                a_hi = a_lo + np.asarray(a.ncells) * domain.level_spacing(lvl)
                c_lo = domain.cell_lower(lvl, c.lower)
                c_hi = c_lo + np.asarray(c.ncells) * domain.level_spacing(lvl)
                if _boxes_intersect(a_lo, a_hi, c_lo, c_hi):
                    findings.append(Finding(
                        "SAME_LEVEL_OVERLAP", Severity.ERROR,
                        f"level={lvl} 块#{a.block_id} 与块#{c.block_id} "
                        f"内部单元重叠，有效值存在歧义",
                        (a.block_id, c.block_id)))

    # 3) 数据空洞：在每级全局网格上投影覆盖，再检查最细可用覆盖是否铺满域
    findings.extend(_find_holes(domain, blocks))

    # 4) 嵌套：每个非 0 级块必须落在某个粗一级块的覆盖区内
    for b in blocks:
        if b.level == 0:
            continue
        parents = [p for p in blocks if p.level == b.level - 1]
        ok = any(nested_under(p.lower, p.ncells, b.lower, b.ncells,
                              domain.refinement)
                 for p in parents)
        if not ok and parents:
            findings.append(Finding(
                "NESTING_GAP", Severity.ERROR,
                f"块#{b.block_id} (level={b.level}) 未嵌套在任何 level="
                f"{b.level - 1} 块内，属悬空细化",
                (b.block_id,)))

    # 5) 相邻级别跳跃（2:1 约束）：物理相邻块级别差不得超过 1
    if check_level_jump:
        findings.extend(_find_level_jumps(domain, blocks))

    return findings


def _find_holes(domain: Domain, blocks: list) -> list[Finding]:
    if not blocks:
        return [Finding("HOLE", Severity.ERROR, "层级中没有任何块")]
    top = max(b.level for b in blocks)
    n_top = domain.level_ncells(top)
    covered = np.zeros(tuple(int(v) for v in n_top), dtype=bool)
    h_top = domain.level_spacing(top)
    origin = np.asarray(domain.origin)
    for b in blocks:
        scale = domain.refinement ** (top - b.level)
        lo = np.asarray(b.lower) * scale
        n = np.asarray(b.ncells) * scale
        lo = np.clip(lo, 0, n_top)
        hi = np.clip(lo + n, 0, n_top)
        if np.any(hi <= lo):
            continue
        sl = tuple(slice(int(a), int(z)) for a, z in zip(lo, hi))
        covered[sl] = True
    n_hole = int(np.sum(~covered))
    if n_hole == 0:
        return []
    # 取第一个空洞单元的物理位置，方便定位
    first = np.argwhere(~covered)[0]
    center = origin + (first.astype(float) + 0.5) * h_top
    return [Finding(
        "HOLE", Severity.ERROR,
        f"在最细级别 level={top} 上发现 {n_hole} 个未覆盖单元，"
        f"首个空洞中心≈{np.round(center, 4).tolist()}",
        tuple(sorted(b.block_id for b in blocks)),
        {"hole_cells": n_hole, "first_hole_global_index":
         tuple(int(v) for v in first)})]


def _find_level_jumps(domain: Domain, blocks: list) -> list[Finding]:
    """2:1 相邻约束：物理上互为邻居（共面/共边）且级别差 > 1 才告警。

    一个块完全包含另一个块属于正常嵌套，不算相邻跳跃。
    """
    findings: list[Finding] = []
    for b in blocks:
        b_lo = domain.cell_lower(b.level, b.lower)
        b_hi = b_lo + np.asarray(b.ncells) * domain.level_spacing(b.level)
        for c in blocks:
            if c.block_id == b.block_id or abs(c.level - b.level) <= 1:
                continue
            c_lo = domain.cell_lower(c.level, c.lower)
            c_hi = c_lo + np.asarray(c.ncells) * domain.level_spacing(c.level)
            # 完全包含（任一方向）→ 正常嵌套，跳过
            if (np.all(c_lo <= b_lo + 1e-12) and np.all(b_hi <= c_hi + 1e-12)) or \
               (np.all(b_lo <= c_lo + 1e-12) and np.all(c_hi <= b_hi + 1e-12)):
                continue
            # 物理接触才是邻居：每轴投影都相交，且至少一轴共面（间距≈0）
            overlap_axes = np.sum(
                (np.minimum(b_hi, c_hi) - np.maximum(b_lo, c_lo)) > 1e-12)
            touch = np.any(np.abs(np.r_[b_hi - c_lo, c_hi - b_lo]) < 1e-12)
            if overlap_axes >= domain.ndim - 1 and touch:
                findings.append(Finding(
                    "LEVEL_JUMP", Severity.WARNING,
                    f"块#{b.block_id}(L{b.level}) 与块#{c.block_id}"
                    f"(L{c.level}) 相邻但级别差 >1，违反 2:1 相邻约束",
                    (b.block_id, c.block_id)))
    uniq: dict[tuple[int, int], Finding] = {}
    for f in findings:
        key = tuple(sorted(f.block_ids))
        uniq.setdefault(key, f)
    return list(uniq.values())


def coverage_summary(domain: Domain, blocks: list) -> dict:
    """可量化的覆盖参照：最细级别覆盖率、各级有效/幽灵 DOF。"""
    if not blocks:
        return {"coverage_fraction": 0.0}
    top = max(b.level for b in blocks)
    n_top = domain.level_ncells(top)
    covered = np.zeros(tuple(int(v) for v in n_top), dtype=bool)
    for b in blocks:
        scale = domain.refinement ** (top - b.level)
        lo = np.asarray(b.lower) * scale
        hi = lo + np.asarray(b.ncells) * scale
        lo = np.clip(lo, 0, n_top)
        hi = np.clip(hi, 0, n_top)
        sl = tuple(slice(int(a), int(z)) for a, z in zip(lo, hi))
        covered[sl] = True
    per_level = {}
    for lvl in sorted({b.level for b in blocks}):
        group = [b for b in blocks if b.level == lvl]
        per_level[lvl] = {
            "blocks": len(group),
            "interior_dof": int(sum(b.data.size for b in group)),
            "ghost_dof": int(sum(b.ghost_data.size - b.data.size
                                 for b in group if b.ghost_data is not None)),
        }
    return {"top_level": top,
            "coverage_fraction": float(np.mean(covered)),
            "covered_top_cells": int(np.sum(covered)),
            "total_top_cells": int(covered.size),
            "per_level": per_level}
