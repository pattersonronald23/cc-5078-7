"""层级网格结构诊断：所有问题显式报告，不靠数组顺序掩盖。

诊断项
------
- SAME_LEVEL_OVERLAP : 同级两个块的内部单元相交（有效值选择会有歧义，必须显式化）
- HOLE               : 域内存在任何级别都未覆盖的单元（数据空洞）
- OUT_OF_DOMAIN      : 块越出计算域
- MISALIGNED         : 块下界未落在级别网格/粗网格线上
- GHOST_SHAPE        : 幽灵数组形状与声明的 ghost_cells 不符
- GHOST_CONFLICT     : 父块幽灵单元与同坐标细块真采样值/覆盖率冲突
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

    # 5) 细层空洞：在“细块所声明的级别范围”内，粗父块被挖空却无细块补齐
    findings.extend(_find_fine_holes(domain, blocks))

    # 6) 父块幽灵与细块真采样冲突：幽灵不能冒充有效值，也不能与真值矛盾
    findings.extend(_find_ghost_conflicts(domain, semantics, blocks))

    # 7) 相邻级别跳跃（2:1 约束）：物理相邻块级别差不得超过 1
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


def _find_fine_holes(domain: Domain, blocks: list) -> list[Finding]:
    """细层空洞：落在域内部、且有块覆盖邻居的未覆盖原子单元。

    与全局 HOLE 的区别：HOLE 报告所有未覆盖原子单元；FINE_HOLE 只报告
    内部漏铺的缺口（四周已由某级别块覆盖，唯独此处缺块），这类缺口通常
    是父块占位后细块未补齐。域边界处本来就该留白的情形不会被误判。
    """
    if not blocks:
        return []
    top = max(b.level for b in blocks)
    n_top = np.asarray(domain.level_ncells(top), dtype=np.int64)
    covered = np.zeros(tuple(int(v) for v in n_top), dtype=bool)
    for b in blocks:
        s = domain.refinement ** (top - b.level)
        lo = np.clip(np.asarray(b.lower) * s, 0, n_top)
        hi = np.clip(lo + np.asarray(b.ncells) * s, 0, n_top)
        sl = tuple(slice(int(a), int(z)) for a, z in zip(lo, hi))
        covered[sl] = True
    gaps = np.argwhere(~covered)
    if gaps.size == 0:
        return []
    enclosed: list[np.ndarray] = []
    for idx in gaps:
        on_boundary = any(idx[d] == 0 or idx[d] == n_top[d] - 1
                          for d in range(domain.ndim))
        if on_boundary:
            continue
        for axis in range(domain.ndim):
            hit = False
            for delta in (-1, 1):
                nb = np.array(idx, dtype=np.int64)
                nb[axis] += delta
                if covered[tuple(nb)]:
                    hit = True
                    break
            if hit:
                enclosed.append(idx)
                break
    if not enclosed:
        return []
    first = enclosed[0]
    center = (np.asarray(domain.origin)
              + (first + 0.5) * domain.level_spacing(top))
    return [Finding(
        "FINE_HOLE", Severity.ERROR,
        f"细化区域内漏铺 {len(enclosed)} 个原子单元，首个≈"
        f"{np.round(center, 4).tolist()}（父块占位但细块未补齐）",
        tuple(sorted(b.block_id for b in blocks)),
        {"fine_hole_cells": len(enclosed),
         "first_hole_global_index": tuple(int(v) for v in first)})]


def _find_ghost_conflicts(domain: Domain, semantics: Semantics,
                          blocks: list) -> list[Finding]:
    """幽灵值冲突检查：同级别、同一物理单元的幽灵值与邻块真采样必须一致。

    幽灵只是边界缓存，不参与求值。同级别块共享同一张全局网格，同一全局单元
    的物理盒子完全相同，所以 b 的幽灵单元与邻块的内部单元在此应给出同一值。
    数值一致说明幽灵是合法接口缓存；不一致说明幽灵与真实采样矛盾，不能被
    误当成有效数据。

    跨级别不做这种比较：不同级别的单元盒子不同，单元平均本就不同，把差异
    算作冲突会误报。
    """
    findings: list[Finding] = []
    tol = 1e-9
    seen: set[tuple[int, int]] = set()
    by_level: dict[int, list] = {}
    for b in blocks:
        by_level.setdefault(b.level, []).append(b)
    for b in blocks:
        if b.ghost_data is None or b.ghost_cells <= 0:
            continue
        g_band = b.ghost_cells
        for other in by_level.get(b.level, []):
            if other.block_id == b.block_id:
                continue
            pair = tuple(sorted((b.block_id, other.block_id)))
            if pair in seen:
                continue
            # 交集全局索引范围（同级别网格）
            lo = np.maximum(np.asarray(b.lower) - g_band,
                            np.asarray(other.lower))
            hi = np.minimum(
                np.asarray(b.lower) + np.asarray(b.ncells) + g_band,
                np.asarray(other.lower) + np.asarray(other.ncells))
            if np.any(hi <= lo):
                continue
            for gc in np.ndindex(*(hi - lo)):
                gidx = lo + np.asarray(gc)
                lb = tuple(int(v) for v in gidx - np.asarray(b.lower)
                           + g_band)
                lo_o = tuple(int(v) for v in gidx - np.asarray(other.lower))
                if any(l < 0 or l >= s for l, s in
                       zip(lb, b.ghost_data.shape)):
                    continue
                if any(l < 0 or l >= s for l, s in
                       zip(lo_o, other.data.shape)):
                    continue
                bv = float(b.ghost_data[lb])
                ov = float(other.data[lo_o])
                if abs(bv - ov) > tol:
                    seen.add(pair)
                    findings.append(Finding(
                        "GHOST_CONFLICT", Severity.WARNING,
                        f"块#{b.block_id} 幽灵单元 {bv:.6g} 与块#"
                        f"{other.block_id} 同单元真采样 {ov:.6g} 冲突"
                        f"（差 {abs(bv - ov):.3e}，全局索引"
                        f"{tuple(int(v) for v in gidx)}）",
                        (b.block_id, other.block_id),
                        {"kind": "value", "ghost_value": bv,
                         "fine_value": ov,
                         "global_index": tuple(int(v) for v in gidx)}))
                    break
    return findings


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
        return {"coverage_fraction": 0.0, "effective_coverage_fraction": 0.0}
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


def overlap_convention(domain: Domain, blocks: list) -> dict:
    """细粗层重叠是否符合约定。

    约定：细块必须完整落在某个粗一级块内（父子嵌套），细块覆盖区由细层
    真采样给出、粗父块相应单元成为“占位”（不重复累加）。据此给出：
      - fine_blocks               : 所有非 0 级块数
      - nested_fine_blocks        : 完整嵌套在粗一级块内的细块数
      - unsupported_fine_blocks   : 细块越出粗父块/无父块的数目（应为 0）
      - overlap_volume_fraction   : 细块体积 / 被其覆盖的父块体积（≤1）
      - convention_ok             : 无悬空细块且重叠比例不超过 1
    """
    by_level: dict[int, list] = {}
    for b in blocks:
        by_level.setdefault(b.level, []).append(b)
    fine_blocks = [b for b in blocks if b.level > 0]
    nested = 0
    unsupported: list[int] = []
    fine_vol = 0.0
    parent_vol = 0.0
    for b in fine_blocks:
        h_f = np.prod(domain.level_spacing(b.level))
        fine_vol += h_f * float(np.prod(b.ncells))
        host = next((p for p in by_level.get(b.level - 1, [])
                     if nested_under(p.lower, p.ncells, b.lower, b.ncells,
                                     domain.refinement)), None)
        if host is None:
            unsupported.append(b.block_id)
            continue
        nested += 1
        h_p = np.prod(domain.level_spacing(host.level))
        parent_vol += h_p * float(np.prod(host.ncells))
    frac = (fine_vol / parent_vol) if parent_vol > 0 else 0.0
    return {
        "fine_blocks": len(fine_blocks),
        "nested_fine_blocks": nested,
        "unsupported_fine_blocks": tuple(unsupported),
        "overlap_volume_fraction": float(min(frac, 1.0)),
        "convention_ok": bool(not unsupported and frac <= 1.0 + 1e-12),
    }


def seam_quantities(domain: Domain, blocks: list, semantics: Semantics,
                    tolerance: float = 1e-8) -> dict:
    """跨级别接缝的数值差（与层级求值一致，可被维护脚本直接核对）。

    返回 seam_pairs / seam_rms / seam_max_abs / seam_within_tolerance。
    NODE 语义比较共享节点；CELL_AVERAGE 比较粗单元均值与细子单元体积加权均值。
    """
    diffs: list[float] = []
    r = domain.refinement
    for coarse in blocks:
        for fine in blocks:
            if fine.level != coarse.level + 1:
                continue
            gc_lo = np.asarray(fine.lower) // r
            gc_hi = (np.asarray(fine.lower) + np.asarray(fine.ncells)
                     + r - 1) // r
            c_lo = np.asarray(coarse.lower)
            c_hi = c_lo + np.asarray(coarse.ncells)
            lo = np.maximum(gc_lo, c_lo)
            hi = np.minimum(gc_hi, c_hi)
            if np.any(hi <= lo):
                continue
            for gc in np.ndindex(*(hi - lo)):
                g = lo + np.asarray(gc)
                lc = tuple(int(v) for v in g - c_lo)
                vals = []
                ok = True
                if semantics == Semantics.NODE:
                    gf = g * r
                    lf = tuple(int(v) for v in gf - np.asarray(fine.lower))
                    if all(0 <= a < s for a, s in
                           zip(lf, fine.data.shape)):
                        diffs.append(float(coarse.data[lc]
                                           - fine.data[lf]))
                else:
                    child_lo = g * r
                    for off in np.ndindex((r,) * domain.ndim):
                        lf = tuple(int(v) for v in
                                   child_lo + np.asarray(off)
                                   - np.asarray(fine.lower))
                        if all(0 <= a < s for a, s in
                               zip(lf, fine.data.shape)):
                            vals.append(float(fine.data[lf]))
                        else:
                            ok = False
                            break
                    if ok and vals:
                        diffs.append(float(coarse.data[lc] - np.mean(vals)))
    if not diffs:
        return {"seam_pairs": 0, "seam_rms": 0.0, "seam_max_abs": 0.0,
                "seam_within_tolerance": True}
    a = np.asarray(diffs)
    return {"seam_pairs": int(a.size),
            "seam_rms": float(np.sqrt(np.mean(a ** 2))),
            "seam_max_abs": float(np.max(np.abs(a))),
            "seam_within_tolerance": bool(np.max(np.abs(a)) <= tolerance)}
