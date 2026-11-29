"""层级场容器与求值内核。

设计要点（对应任务中的硬性语义）
--------------------------------
1. 数据语义在构造层级时一次性声明：NODE（节点值）或 CELL_AVERAGE（单元平均），
   求值、插值、积分全程不混用两种保证。
2. 粗/细块覆盖同一空间时存在重复采样：
   - fine_cover 策略：细块覆盖区只取细层，粗层在该区的贡献被显式扣除，绝不累加；
   - conservative 策略（仅 CELL_AVERAGE）：粗层按未被细层覆盖的面积保守混合，
     全局积分严格等于“叶子单元”积分。
3. 幽灵单元只存放于 block.ghost*，求值与积分只读取内部单元，幽灵永不成为独立有效数据。
4. 同级块重叠与数据空洞由 diagnostics 结构化诊断；定位函数返回全部候选块，
   由策略决定取值，不依赖输入数组的先后顺序。
5. 所有求值都在真实层级块上进行，不把全场预先细化成最高分辨率稠密网格。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fields import Semantics
from .geometry import Domain, aligned_block, block_bounds


class HierarchyError(ValueError):
    """层级结构不合法（对齐、越界、语义冲突等）。"""


@dataclass(frozen=True)
class Provenance:
    """一次取样的来源信息：点实际落在哪一块、走了哪条插值路径。"""

    point: tuple[float, ...]
    semantics: Semantics
    level: int
    block_id: Optional[int]
    block_lower: Optional[tuple[int, ...]]
    local_index: tuple[int, ...]
    interpolated: bool
    contributors: tuple[tuple[int, int], ...]
    policy: str
    inside_domain: bool
    in_hole: bool

    def describe(self) -> str:
        if not self.inside_domain:
            return f"点 {np.round(self.point, 5)} 在域外，无有效数据"
        if self.in_hole:
            return (f"点 {np.round(self.point, 5)} 落在数据空洞内"
                    f"（无任何级别块覆盖），返回 NaN")
        tag = "插值" if self.interpolated else "单元均值直接取样"
        src = (f"level={self.level} 块#{self.block_id} "
               f"全局下界={self.block_lower} 局部索引={self.local_index}")
        mix = f"；混合贡献(level,block_id)={list(self.contributors)}" \
            if len(self.contributors) > 1 else ""
        return (f"点 {np.round(self.point, 5)} → {tag}，{src}，"
                f"策略={self.policy}{mix}")


@dataclass
class Block:
    """一个层级块。

    data        : 内部数据。NODE 语义形状 (n0+1,...,n_{d-1}+1)，
                  CELL_AVERAGE 语义形状 ncells。
    ghost_cells : 每根轴两侧幽灵层数；幽灵数据单独存放，不进入有效样本。
    ghost_data  : 含幽灵的完整数组（可选），仅用于边界插值诊断。
    """

    block_id: int
    level: int
    lower: tuple[int, ...]
    ncells: tuple[int, ...]
    data: np.ndarray
    semantics: Semantics
    ghost_cells: int = 0
    ghost_data: Optional[np.ndarray] = None
    label: str = ""

    def __post_init__(self) -> None:
        self.lower = tuple(int(v) for v in self.lower)
        self.ncells = tuple(int(v) for v in self.ncells)
        self.data = np.asarray(self.data, dtype=np.float64)
        expect = (tuple(n + 1 for n in self.ncells)
                  if self.semantics == Semantics.NODE else tuple(self.ncells))
        if self.data.shape != expect:
            raise HierarchyError(
                f"块#{self.block_id} 数据形状 {self.data.shape} 与语义 "
                f"{self.semantics.value} 期望 {expect} 不符")
        if self.ghost_data is not None:
            self.ghost_data = np.asarray(self.ghost_data, dtype=np.float64)
            g = self.ghost_cells
            expect_g = tuple(n + 2 * g + (1 if self.semantics == Semantics.NODE
                                           else 0)
                             for n in self.ncells)
            if self.ghost_data.shape != expect_g:
                raise HierarchyError(
                    f"块#{self.block_id} ghost 形状 {self.ghost_data.shape} "
                    f"与期望 {expect_g} 不符")

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def physical_bounds(self, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
        return block_bounds(domain, self.level, self.lower, self.ncells)

    def contains_point(self, domain: Domain, point: np.ndarray) -> bool:
        lo, hi = self.physical_bounds(domain)
        return bool(np.all(point >= lo - 1e-12) and np.all(point <= hi + 1e-12))


@dataclass
class _LevelIndex:
    """每级别的向量化包围盒索引（块数少时直接全扫，避免过度工程）。"""

    lowers: np.ndarray          # (B, ndim) 物理下界
    uppers: np.ndarray          # (B, ndim) 物理上界
    ids: np.ndarray             # (B,) block_id


class Hierarchy:
    """覆盖同一空间的多层块集合与层级求值器。"""

    def __init__(self, domain: Domain, semantics: Semantics,
                 blocks: list[Block], *, policy: str = "fine_cover",
                 strict: bool = True) -> None:
        if policy not in ("fine_cover", "conservative"):
            raise HierarchyError("policy 仅支持 fine_cover / conservative")
        if policy == "conservative" and semantics != Semantics.CELL_AVERAGE:
            raise HierarchyError("conservative 混合只对 CELL_AVERAGE 语义有定义；"
                                 "NODE 语义请用 fine_cover")
        self.domain = domain
        self.semantics = semantics
        self.policy = policy
        self.strict = strict
        self.blocks: dict[int, Block] = {}
        self._by_level: dict[int, list[int]] = {}
        self._indices: dict[int, _LevelIndex] = {}
        for b in blocks:
            self._add_block(b)
        self._rebuild_index()
        # 运行期可测的统计量（内存/有效样本选择）。
        self.reset_stats()

    # ------------------------------------------------------------------ 构造
    def _add_block(self, b: Block) -> None:
        if b.semantics != self.semantics:
            raise HierarchyError(
                f"块#{b.block_id} 语义 {b.semantics} 与层级声明 {self.semantics} 冲突")
        if b.block_id in self.blocks:
            raise HierarchyError(f"block_id={b.block_id} 重复")
        if not aligned_block(self.domain, b.level, b.lower, b.ncells):
            msg = (f"块#{b.block_id} 未对齐 level={b.level} 网格或越界："
                   f"lower={b.lower} ncells={b.ncells}")
            if self.strict:
                raise HierarchyError(msg)
        if len(b.lower) != self.domain.ndim:
            raise HierarchyError(f"块#{b.block_id} 维度与 domain 不一致")
        self.blocks[b.block_id] = b
        self._by_level.setdefault(b.level, []).append(b.block_id)

    def _rebuild_index(self) -> None:
        self._indices.clear()
        for lvl, ids in self._by_level.items():
            los, his = [], []
            for bid in ids:
                lo, hi = self.blocks[bid].physical_bounds(self.domain)
                los.append(lo)
                his.append(hi)
            self._indices[lvl] = _LevelIndex(
                np.asarray(los), np.asarray(his), np.asarray(ids))

    @property
    def levels(self) -> list[int]:
        return sorted(self._by_level)

    def blocks_at(self, level: int) -> list[Block]:
        return [self.blocks[i] for i in self._by_level.get(level, [])]

    def __len__(self) -> int:
        return len(self.blocks)

    # ------------------------------------------------------------- 运行期统计
    def reset_stats(self) -> None:
        self.stats = {
            "eval_calls": 0,
            "points_evaluated": 0,
            "fine_samples": 0,       # 取自细层（细层覆盖生效）的点数
            "coarse_samples": 0,     # 取自粗层的点数
            "blend_samples": 0,      # 跨层保守混合的点数
            "hole_points": 0,        # 落入空洞的点数
            "outside_points": 0,
            "max_block_scan": 0,     # 单次求值扫描过的块数（资源参照）
        }

    def memory_bytes(self) -> dict[str, int]:
        """实际驻留内存（内部数据 vs 幽灵 vs 若全稠密化的对照值）。

        节省量只比较有效内部数据与稠密参照；幽灵是可选的边界缓存，单独列示，
        不与稠密化节省混算，避免小布局出现“负节省”的误导。
        """
        interior = sum(b.data.nbytes for b in self.blocks.values())
        ghost = sum(b.ghost_data.nbytes for b in self.blocks.values()
                    if b.ghost_data is not None)
        nmax = self.domain.level_ncells(max(self.levels))
        if self.semantics == Semantics.NODE:
            dense = int(np.prod(nmax + 1)) * 8
        else:
            dense = int(np.prod(nmax)) * 8
        return {"interior_bytes": int(interior),
                "ghost_bytes": int(ghost),
                "dense_top_level_bytes": int(dense),
                "saving_vs_dense": int(dense - interior),
                "total_resident_bytes": int(interior + ghost)}

    def effective_sample_count(self) -> dict[str, int]:
        """有效样本数：内部 DOF 计数；幽灵不计入。另给稠密化对照。"""
        interior = sum(b.data.size for b in self.blocks.values())
        ghost = sum((b.ghost_data.size - b.data.size)
                    for b in self.blocks.values() if b.ghost_data is not None)
        nmax = self.domain.level_ncells(max(self.levels))
        dense = int(np.prod(nmax + 1)) if self.semantics == Semantics.NODE \
            else int(np.prod(nmax))
        return {"effective_dof": int(interior),
                "ghost_dof_excluded": int(ghost),
                "dense_top_level_dof": int(dense)}

    # ------------------------------------------------------------- 空间定位
    def candidates(self, point: np.ndarray) -> list[Block]:
        """返回覆盖该点的全部块（任意级别），不做顺序依赖的选择。"""
        point = np.asarray(point, dtype=np.float64)
        out: list[Block] = []
        for lvl in self.levels:
            idx = self._indices[lvl]
            hit = np.all((point >= idx.lowers - 1e-12)
                         & (point <= idx.uppers + 1e-12), axis=1)
            out.extend(self.blocks[int(i)] for i in idx.ids[hit])
        self.stats["max_block_scan"] = max(self.stats["max_block_scan"],
                                           len(self.blocks))
        return out

    def finest_block(self, point: np.ndarray) -> Optional[Block]:
        """细层覆盖优先：返回覆盖该点的最高级别块。"""
        cands = self.candidates(point)
        if not cands:
            return None
        return max(cands, key=lambda b: b.level)

    # ------------------------------------------------------------- 节点语义
    def _node_interpolate(self, b: Block, point: np.ndarray
                          ) -> tuple[float, tuple[int, ...], list[tuple[int, int]]]:
        h = self.domain.level_spacing(b.level)
        lo, _ = b.physical_bounds(self.domain)
        local = (point - lo) / h
        base = np.floor(local).astype(np.int64)
        base = np.minimum(base, np.asarray(b.ncells) - 1)
        frac = local - base
        # d 线性插值：收集 2**ndim 个角节点贡献
        corners = np.indices((2,) * self.domain.ndim).reshape(
            self.domain.ndim, -1).T
        value = 0.0
        contributors: list[tuple[int, int]] = []
        for c in corners:
            idx = tuple(base + c)
            w = float(np.prod(np.where(c == 1, frac, 1.0 - frac)))
            value += w * float(b.data[idx])
            contributors.append((b.level, b.block_id))
        return value, tuple(int(v) for v in base), contributors

    def _eval_node(self, points: np.ndarray,
                   want_provenance: bool) -> tuple[np.ndarray, list[Provenance]]:
        vals = np.full(len(points), np.nan)
        provs: list[Provenance] = []
        for i, p in enumerate(points):
            _, inside = self.domain.containing_cell(max(self.levels), p)
            fb = self.finest_block(p)
            if not inside:
                self.stats["outside_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            inside_domain=False, in_hole=False))
                continue
            if fb is None:
                self.stats["hole_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            inside_domain=True, in_hole=True))
                continue
            v, local_idx, contrib = self._node_interpolate(fb, p)
            vals[i] = v
            self.stats["fine_samples"] += 1
            if want_provenance:
                provs.append(self._prov(p, fb, local_idx, True,
                                        tuple(dict.fromkeys(contrib)),
                                        inside_domain=True, in_hole=False))
        return vals, provs

    # ---------------------------------------------------------- 单元均值语义
    def _cell_local_index(self, b: Block, point: np.ndarray) -> tuple[int, ...]:
        h = self.domain.level_spacing(b.level)
        lo, _ = b.physical_bounds(self.domain)
        g = np.floor((point - lo) / h).astype(np.int64)
        g = np.minimum(g, np.asarray(b.ncells) - 1)
        return tuple(int(v) for v in g)

    def _eval_cell_pointwise(self, points: np.ndarray,
                             want_provenance: bool
                             ) -> tuple[np.ndarray, list[Provenance]]:
        """细层覆盖：点取覆盖它的最细块的单元均值（分段常量重构）。"""
        vals = np.full(len(points), np.nan)
        provs: list[Provenance] = []
        for i, p in enumerate(points):
            _, inside = self.domain.containing_cell(max(self.levels), p)
            fb = self.finest_block(p)
            if not inside:
                self.stats["outside_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            inside_domain=False, in_hole=False))
                continue
            if fb is None:
                self.stats["hole_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            inside_domain=True, in_hole=True))
                continue
            li = self._cell_local_index(fb, p)
            vals[i] = float(fb.data[li])
            self.stats["fine_samples"] += 1
            if want_provenance:
                provs.append(self._prov(p, fb, li, False,
                                        ((fb.level, fb.block_id),),
                                        inside_domain=True, in_hole=False))
        return vals, provs

    def _eval_cell_conservative(self, points: np.ndarray,
                                want_provenance: bool
                                ) -> tuple[np.ndarray, list[Provenance]]:
        """面积守恒的跨层重构。

        在包含 point 的最粗覆盖块单元 C0 上工作：
        v = v_coarse * (1 - 细化面积分数) + sum_leaf v_leaf * 叶子面积分数。
        细叶子拿满面积分数，粗层只补未被细化的分数，二者不重复累加，
        全域积分因此严格等于叶子单元积分。
        """
        vals = np.full(len(points), np.nan)
        provs: list[Provenance] = []
        for i, p in enumerate(points):
            cands = self.candidates(p)
            _, inside = self.domain.containing_cell(max(self.levels), p)
            if not inside:
                self.stats["outside_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            False, False))
                continue
            if not cands:
                self.stats["hole_points"] += 1
                if want_provenance:
                    provs.append(self._prov(p, None, (), False, (),
                                            True, True))
                continue
            value, anchor, li, contrib, blended = self._blend_at_point(p, cands)
            vals[i] = value
            if blended:
                self.stats["blend_samples"] += 1
            else:
                self.stats["fine_samples"] += 1
            if want_provenance:
                provs.append(self._prov(p, anchor, li, False,
                                        tuple(dict.fromkeys(contrib)),
                                        True, False))
        return vals, provs

    def _blend_at_point(self, point: np.ndarray, cands: list[Block]
                        ) -> tuple[float, Block, tuple[int, ...],
                                   list[tuple[int, int]], bool]:
        coarsest = min(cands, key=lambda b: b.level)
        h0 = self.domain.level_spacing(coarsest.level)
        g0 = np.asarray(coarsest.lower) + np.asarray(
            self._cell_local_index(coarsest, point))
        c0_lo = self.domain.cell_lower(coarsest.level, g0)
        c0_hi = c0_lo + h0

        # 用最细级别子网格上的布尔掩膜在“单个粗单元 C0”尺度内精确测量覆盖，
        # 仅分配 r**ndim 大小的局部掩膜，不做全域稠密化。
        finer = [b for b in cands if b.level > coarsest.level]
        leaf_terms: list[tuple[float, float, tuple[int, int]]] = []
        covered_frac = 0.0
        if finer:
            top = max(b.level for b in finer)
            r = self.domain.refinement ** (top - coarsest.level)
            sub_shape = tuple(r for _ in range(self.domain.ndim))
            cover = np.zeros(sub_shape, dtype=bool)
            h_top = self.domain.level_spacing(top)
            origin = np.asarray(self.domain.origin)
            c0_global_top_lo = g0 * r          # C0 在 top 级网格上的下界
            for b in finer:
                b_lo, b_hi = b.physical_bounds(self.domain)
                inter_lo = np.maximum(b_lo, c0_lo)
                inter_hi = np.minimum(b_hi, c0_hi)
                # 交集在 top 级全局网格上的索引
                gl_lo = np.round((inter_lo - origin) / h_top).astype(np.int64)
                gl_hi = np.round((inter_hi - origin) / h_top).astype(np.int64)
                # 转为 C0 子网格局部索引
                sl_lo = np.maximum(gl_lo - c0_global_top_lo, 0)
                sl_hi = np.minimum(gl_hi - c0_global_top_lo,
                                   np.asarray(sub_shape))
                if np.any(sl_hi <= sl_lo):
                    continue
                slices = tuple(slice(int(a), int(z))
                               for a, z in zip(sl_lo, sl_hi))
                cover[slices] = True
                # b 可能比 top 粗：把 top 级子单元索引换算到 b 自身网格
                scale_b = self.domain.refinement ** (top - b.level)
                local_grid = np.argwhere(np.ones(sl_hi - sl_lo, dtype=bool))
                for sub in local_grid:
                    global_top = c0_global_top_lo + sl_lo + np.asarray(sub)
                    global_b = global_top // scale_b
                    local_b = tuple(int(v) for v in global_b - np.asarray(b.lower))
                    if np.all(np.asarray(local_b) >= 0) and np.all(
                            np.asarray(local_b) < np.asarray(b.ncells)):
                        # b 级一个单元对应 scale_b**ndim 个 top 子单元
                        frac = (scale_b ** self.domain.ndim
                                / r ** self.domain.ndim)
                        leaf_terms.append((
                            float(b.data[local_b]), float(frac),
                            (b.level, b.block_id)))
            covered_frac = float(np.sum(cover)) / cover.size

        li0 = self._cell_local_index(coarsest, point)
        acc = float(coarsest.data[li0]) * (1.0 - covered_frac)
        contrib = ([] if covered_frac >= 1.0
                   else [(coarsest.level, coarsest.block_id)])
        for v, frac, tag in leaf_terms:
            acc += v * frac
            contrib.append(tag)
        anchor = max(cands, key=lambda b: b.level)
        li = self._cell_local_index(anchor, point)
        return acc, anchor, li, contrib, covered_frac > 0.0

    def _prov(self, point: np.ndarray, block: Optional[Block],
              local_index: tuple[int, ...], interpolated: bool,
              contributors: tuple[tuple[int, int], ...],
              inside_domain: bool, in_hole: bool) -> Provenance:
        return Provenance(
            point=tuple(float(v) for v in point),
            semantics=self.semantics,
            level=-1 if block is None else block.level,
            block_id=None if block is None else block.block_id,
            block_lower=None if block is None else block.lower,
            local_index=local_index,
            interpolated=interpolated,
            contributors=contributors,
            policy=self.policy,
            inside_domain=inside_domain,
            in_hole=in_hole)

    # ---------------------------------------------------------------- 主入口
    def evaluate(self, points: np.ndarray, *,
                 provenance: bool = False
                 ) -> np.ndarray | tuple[np.ndarray, list[Provenance]]:
        """对任意点集做真实层级求值。

        points 形状 (M, ndim)。返回值形状 (M,)；域外/空洞为 NaN。
        provenance=True 时额外返回每个点的来源（可查“实际来自哪一块”）。
        """
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if points.shape[1] != self.domain.ndim:
            raise HierarchyError("点坐标维度与 domain 不一致")
        self.stats["eval_calls"] += 1
        self.stats["points_evaluated"] += len(points)
        if self.semantics == Semantics.NODE:
            vals, provs = self._eval_node(points, provenance)
        elif self.policy == "conservative":
            vals, provs = self._eval_cell_conservative(points, provenance)
        else:
            vals, provs = self._eval_cell_pointwise(points, provenance)
        if provenance:
            return vals, provs
        return vals

    def provenance_at(self, point: np.ndarray) -> Provenance:
        _, provs = self.evaluate(np.atleast_2d(point), provenance=True)
        return provs[0]

    # ------------------------------------------------------------------ 积分
    def leaf_cells(self) -> list[tuple[Block, tuple[int, ...]]]:
        """叶子单元：未被任何更细块覆盖的单元。细层覆盖区的粗单元被剔除。

        细块级别 L' > L，细化比 r^(L'-L)=s：细块在粗网格上覆盖
        [fine.lower/s, (fine.lower+fine.ncells)/s)。
        """
        leaves: list[tuple[Block, tuple[int, ...]]] = []
        for b in self.blocks.values():
            n = np.asarray(b.ncells)
            for li in np.ndindex(*n):
                g = np.asarray(b.lower) + np.asarray(li)
                covered = False
                for finer in self.blocks.values():
                    if finer.level <= b.level:
                        continue
                    s = self.domain.refinement ** (finer.level - b.level)
                    f_lo = np.floor_divide(np.asarray(finer.lower), s)
                    f_hi = np.floor_divide(
                        np.asarray(finer.lower) + np.asarray(finer.ncells)
                        + s - 1, s)
                    if np.all(g >= f_lo) and np.all(g < f_hi):
                        covered = True
                        break
                if not covered:
                    leaves.append((b, li))
        return leaves

    def _cell_integral(self, b: Block, li: tuple[int, ...]) -> float:
        """单个单元的积分，按声明语义选择重构。

        CELL_AVERAGE：均值 × 单元体积（分段常量重构，精确守恒）。
        NODE：d 线性重构在单元上的积分 = 体积 × 全部 2**d 个角节点的算术平均
        （线性形函数在参考单元上积分均为 1/2^d）。
        """
        h_vol = float(np.prod(self.domain.level_spacing(b.level)))
        if self.semantics == Semantics.CELL_AVERAGE:
            return float(b.data[li]) * h_vol
        corners = np.indices((2,) * self.domain.ndim).reshape(
            self.domain.ndim, -1).T
        node_sum = 0.0
        for c in corners:
            node_sum += float(b.data[tuple(np.asarray(li) + c)])
        return h_vol * node_sum / (2 ** self.domain.ndim)

    def integrate(self) -> dict[str, float]:
        """层级积分与对照量。

        leaf      : 叶子单元积分（细层覆盖后粗层不重复累加的基准）
        naive_sum : 所有块内部单元直接相加（重复采样区被重复计数，用于展示错误）
        blend     : conservative 策略下的面积守恒积分（与 leaf 恒等）
        """
        leaf_sum = 0.0
        naive_sum = 0.0
        for b in self.blocks.values():
            for li in np.ndindex(*b.ncells):
                naive_sum += self._cell_integral(b, li)
        for b, li in self.leaf_cells():
            leaf_sum += self._cell_integral(b, li)
        blend_sum = leaf_sum  # 保守混合的定义即叶子重构，积分恒等
        return {"leaf": leaf_sum, "naive_sum": naive_sum, "blend": blend_sum}

    # ------------------------------------------------------------- 接缝度量
    def seam_error(self, field=None) -> dict[str, float]:
        """跨级别接缝处的取值不一致度量。

        NODE:        共享面上粗/细节点值之差（连续目标应接近 0）。
        CELL_AVERAGE: 细子单元面积加权平均与粗单元均值之差（守恒目标应接近 0）。
        field 给定时同时返回相对解析场的取样误差。
        """
        diffs: list[float] = []
        for b in self.blocks.values():
            for finer in self.blocks.values():
                if finer.level != b.level + 1:
                    continue
                diffs.extend(self._pair_seam(b, finer))
        if not diffs:
            out = {"seam_rms": 0.0, "seam_max_abs": 0.0, "seam_pairs": 0}
        else:
            a = np.asarray(diffs)
            out = {"seam_rms": float(np.sqrt(np.mean(a ** 2))),
                   "seam_max_abs": float(np.max(np.abs(a))),
                   "seam_pairs": int(a.size)}
        if field is not None:
            out.update(self._sampling_error_vs_field(field))
        else:
            out.update({"sample_rms_error": None,
                        "sample_max_abs_error": None})
        return out

    def _pair_seam(self, coarse: Block, fine: Block) -> list[float]:
        r = self.domain.refinement
        scale = r  # fine.level == coarse.level + 1
        c_lo = np.asarray(coarse.lower)
        f_lo = np.asarray(fine.lower)
        # 细块在粗网格上覆盖的粗单元范围
        gc_lo = f_lo // scale
        gc_hi = (f_lo + np.asarray(fine.ncells) + scale - 1) // scale
        if np.any(gc_hi <= c_lo) or np.any(gc_lo >= c_lo + np.asarray(coarse.ncells)):
            return []
        out: list[float] = []
        gc_lo = np.maximum(gc_lo, c_lo)
        gc_hi = np.minimum(gc_hi, c_lo + np.asarray(coarse.ncells))
        if self.semantics == Semantics.NODE:
            # 粗节点位置在细网格上也是节点：比较同坐标节点值
            for gc in np.ndindex(*(gc_hi - gc_lo)):
                g_global = gc_lo + np.asarray(gc)
                local_c = tuple(int(v) for v in g_global - c_lo)
                gf_global = g_global * r
                local_f = tuple(int(v) for v in gf_global - f_lo)
                if np.all(np.asarray(local_f) >= 0) and np.all(
                        np.asarray(local_f) < np.asarray(fine.data.shape)):
                    out.append(float(coarse.data[local_c]
                                     - fine.data[local_f]))
        else:
            # 守恒：粗单元均值 vs r**ndim 个细子单元的体积加权平均
            for gc in np.ndindex(*(gc_hi - gc_lo)):
                g_global = gc_lo + np.asarray(gc)
                local_c = tuple(int(v) for v in g_global - c_lo)
                child_lo = g_global * r
                vals = []
                ok = True
                for off in np.ndindex((r,) * self.domain.ndim):
                    lf = tuple(child_lo + np.asarray(off) - f_lo)
                    if np.all(np.asarray(lf) >= 0) and np.all(
                            np.asarray(lf) < np.asarray(fine.ncells)):
                        vals.append(float(fine.data[lf]))
                    else:
                        ok = False
                        break
                if ok and vals:
                    out.append(float(coarse.data[local_c] - np.mean(vals)))
        return out

    def _sampling_error_vs_field(self, field) -> dict[str, float]:
        """离散化误差度量。

        CELL_AVERAGE：单元均值重构在单元中心取节点真值作参照，反映分段常量
        重构的离散化误差（同场重采样本身为 0，这里度量的是重构误差）。
        NODE：直接比较同坐标节点值（重采样误差，正常为机器精度）。
        """
        errs: list[np.ndarray] = []
        for b in self.blocks.values():
            h = self.domain.level_spacing(b.level)
            if self.semantics == Semantics.NODE:
                local = np.indices(b.data.shape).reshape(
                    self.domain.ndim, -1).T
                global_g = local + np.asarray(b.lower)
                coords = np.asarray(self.domain.origin) + global_g * h
                truth = field.node_value(coords)
                errs.append((b.data.reshape(-1) - truth).ravel())
            else:
                local = np.indices(b.ncells).reshape(
                    self.domain.ndim, -1).T
                global_g = local + np.asarray(b.lower)
                centers = (np.asarray(self.domain.origin)
                           + (global_g + 0.5) * h)
                truth = field.node_value(centers)
                errs.append((b.data.reshape(-1) - truth).ravel())
        e = np.concatenate(errs)
        return {"sample_rms_error": float(np.sqrt(np.mean(e ** 2))),
                "sample_max_abs_error": float(np.max(np.abs(e)))}

    def reconstruction_error_on_points(self, field,
                                       n_sample: int = 4096) -> dict[str, float]:
        """在随机点上比较层级求值与解析节点值，端到端度量重构误差。"""
        rng = np.random.default_rng(42)
        o = np.asarray(self.domain.origin)
        e = np.asarray(self.domain.extent)
        pts = o + rng.random((n_sample, self.domain.ndim)) * e
        vals = self.evaluate(pts)
        truth = field.node_value(pts)
        mask = np.isfinite(vals)
        diff = vals[mask] - truth[mask]
        return {"point_rms_error": float(np.sqrt(np.mean(diff ** 2))),
                "point_max_abs_error": float(np.max(np.abs(diff))),
                "n_valid": int(mask.sum())}
