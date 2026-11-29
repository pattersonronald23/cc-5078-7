"""层级网格几何：坐标原点、级别间距、边界归属与 2:1 嵌套。

约定（显式写出，避免“按输入数组顺序”隐式选择）：
- 坐标为笛卡尔直角坐标，所有块共享同一原点 ``Domain.origin``。
- 级别 ``l`` 的单元宽度 ``h_l = extent / (N0 * r**l)``，r 为细化比（默认 2）。
- 单元 C(l, g) 是半开区间 [o + g*h_l, o + (g+1)*h_l)；
  每根轴上最后一个单元在右边界闭合，即域边界点归该单元所有。
- 节点坐标为 o + g*h_l，g=0..N_l，相邻级别在粗节点处坐标严格重合。
- 合法块的全局单元下界必须是块尺寸的整数倍，且落在该级别全局网格上。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Domain:
    """计算域与基础离散。

    ndim        : 维度（2 或 3）
    origin      : 域原点（含坐标原点检查）
    extent      : 每根轴的域长度
    base_ncells : 0 级网格每轴单元数
    refinement  : 相邻级别细化比 r，粗单元一条边对应 r 条细边
    """

    ndim: int
    origin: tuple[float, ...]
    extent: tuple[float, ...]
    base_ncells: tuple[int, ...]
    refinement: int = 2

    def __post_init__(self) -> None:
        if self.ndim not in (2, 3):
            raise ValueError(f"仅支持 2D/3D，收到 ndim={self.ndim}")
        for name, vals in (("origin", self.origin), ("extent", self.extent),
                           ("base_ncells", self.base_ncells)):
            if len(vals) != self.ndim:
                raise ValueError(f"{name} 长度 {len(vals)} 与 ndim={self.ndim} 不一致")
        if any(e <= 0 for e in self.extent):
            raise ValueError("extent 必须为正")
        if any(n <= 0 for n in self.base_ncells):
            raise ValueError("base_ncells 必须为正")
        if self.refinement < 2:
            raise ValueError("refinement 必须 >= 2（标准 AMR 为 2）")

    @classmethod
    def square(cls, length: float = 1.0, base: int = 8,
               refinement: int = 2) -> "Domain":
        return cls(2, (0.0, 0.0), (length, length), (base, base), refinement)

    @classmethod
    def cube(cls, length: float = 1.0, base: int = 8,
             refinement: int = 2) -> "Domain":
        return cls(3, (0.0, 0.0, 0.0), (length, length, length),
                   (base, base, base), refinement)

    def level_ncells(self, level: int) -> np.ndarray:
        r = self.refinement ** level
        return np.asarray(self.base_ncells, dtype=np.int64) * r

    def level_spacing(self, level: int) -> np.ndarray:
        """级别 level 的单元宽度向量 h_l。"""
        return np.asarray(self.extent, dtype=np.float64) / self.level_ncells(level)

    def cell_lower(self, level: int, gindex: Sequence[int]) -> np.ndarray:
        g = np.asarray(gindex, dtype=np.float64)
        return np.asarray(self.origin) + g * self.level_spacing(level)

    def node_coord(self, level: int, gindex: Sequence[int]) -> np.ndarray:
        # 节点与单元共用同一套全局索引坐标，节点 g 的位置即单元 g 的下界。
        return self.cell_lower(level, gindex)

    def containing_cell(self, level: int,
                        point: Sequence[float]) -> tuple[np.ndarray, bool]:
        """返回点在 level 全局网格中的单元索引，以及是否落在域内。

        边界归属：域上界点归入最后一个单元（闭合），其余按半开区间处理。
        """
        p = np.asarray(point, dtype=np.float64)
        o = np.asarray(self.origin)
        n = self.level_ncells(level)
        h = self.level_spacing(level)
        rel = (p - o) / h
        inside = bool(np.all(p >= o - 1e-12) and np.all(p <= o + h * n + 1e-12))
        g = np.floor(rel).astype(np.int64)
        # 右边界闭合：上界点 floor 会得到 N，夹回 N-1。
        g = np.minimum(g, n - 1)
        g = np.maximum(g, 0)
        return g, inside


def level_spacing(domain: Domain, level: int) -> np.ndarray:
    return domain.level_spacing(level)


def block_bounds(domain: Domain, level: int,
                 lower: Sequence[int], ncells: Sequence[int]
                 ) -> tuple[np.ndarray, np.ndarray]:
    """块在物理空间中的 (下界, 上界)。"""
    lo = domain.cell_lower(level, lower)
    hi = lo + np.asarray(ncells, dtype=np.float64) * domain.level_spacing(level)
    return lo, hi


def parent_cell(domain: Domain, level: int,
                gindex: Sequence[int]) -> tuple[int, np.ndarray]:
    """细单元 gindex（level）所属的粗单元（level-1）全局索引。"""
    if level <= 0:
        raise ValueError("0 级没有父单元")
    r = domain.refinement
    return level - 1, np.floor(np.asarray(gindex) / r).astype(np.int64)


def child_cells(domain: Domain, level: int,
                gindex: Sequence[int]) -> np.ndarray:
    """粗单元 gindex（level）在 level+1 的 r**ndim 个子单元全局索引。

    返回形状 (r**ndim, ndim) 的索引数组，按轴序排列。
    """
    r = domain.refinement
    base = np.asarray(gindex, dtype=np.int64) * r
    offsets = np.indices((r,) * domain.ndim).reshape(domain.ndim, -1).T
    return base + offsets


def aligned_block(domain: Domain, level: int,
                  lower: Sequence[int], ncells: Sequence[int]) -> bool:
    """块下界是否对齐该级别网格、尺寸是否合法、是否完全在域内。"""
    lower = np.asarray(lower, dtype=np.int64)
    ncells = np.asarray(ncells, dtype=np.int64)
    if np.any(ncells <= 0) or np.any(lower < 0):
        return False
    n_level = domain.level_ncells(level)
    if np.any(lower + ncells > n_level):
        return False
    # 块边界必须落在粗网格线上：level 级块下界须是 refinement 的整数倍
    # （level=0 时天然成立），保证父子块共享面、不出现 T 型悬挂歧义。
    if level > 0 and np.any(lower % domain.refinement != 0):
        return False
    return True


def nested_under(parent_lower: Iterable[int], parent_ncells: Iterable[int],
                 child_lower: Iterable[int], child_ncells: Iterable[int],
                 refinement: int) -> bool:
    """子块（细 r 倍网格）是否严格嵌套在父块覆盖的全局单元区间内。"""
    pl, pn = np.asarray(list(parent_lower)), np.asarray(list(parent_ncells))
    cl, cn = np.asarray(list(child_lower)), np.asarray(list(child_ncells))
    fine_parent_lo = pl * refinement
    fine_parent_hi = (pl + pn) * refinement
    return bool(np.all(cl >= fine_parent_lo) and
                np.all(cl + cn <= fine_parent_hi))
