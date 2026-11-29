"""真实层级切片/体图像渲染。

关键约束：图像由 Hierarchy.evaluate 逐像素（或分块）在层级块上求值得到，
不把层级预先展开成最高分辨率稠密网格。为控制大图像的单次内存峰值，
求值按行分块进行，峰值内存可通过 RenderResult.peak_buffer_bytes 度量。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hierarchy import Hierarchy
from .geometry import Domain


@dataclass
class RenderResult:
    image: np.ndarray                  # (ny, nx) 求值结果，空洞为 NaN
    xs: np.ndarray                     # (nx,) 像素中心 x
    ys: np.ndarray                     # (ny,) 像素中心 y
    block_grid: list                   # 绘制有效网格用的块矩形
    seam_segments: list                # 跨级别接缝线段（物理坐标）
    provenance_grid: np.ndarray | None  # 每个像素的来源 block_id（-1=无）
    level_grid: np.ndarray             # 每个像素实际取样级别（-1=无）
    peak_buffer_bytes: int
    chunk_rows: int


def _block_rects(hier: Hierarchy, plane_axes: tuple[int, int],
                 slice_coord: np.ndarray) -> list[dict]:
    ax0, ax1 = plane_axes
    rects = []
    for b in hier.blocks.values():
        if hier.domain.ndim == 3:
            normal = 3 - ax0 - ax1
            lo, hi = b.physical_bounds(hier.domain)
            if not (lo[normal] - 1e-12 <= slice_coord[normal]
                    <= hi[normal] + 1e-12):
                continue
        lo, hi = b.physical_bounds(hier.domain)
        rects.append({"block_id": b.block_id, "level": b.level,
                      "label": b.label,
                      "x0": lo[ax0], "x1": hi[ax0],
                      "y0": lo[ax1], "y1": hi[ax1]})
    return rects


def _seam_segments(hier: Hierarchy, plane_axes: tuple[int, int],
                   slice_coord: np.ndarray) -> list[dict]:
    """层级接缝：细块在切片平面上、与更粗层交界的轮廓线段。

    嵌套 AMR 中细块通常完全位于粗块内部（不共面），真正的“接缝”是细块
    边界盒上从细表示过渡到粗表示的那些边。对每个非最粗级别块，取其在切片
    平面内的矩形四条边，并标注其相邻的粗级别块 id；3D 下要求块包含切片。
    """
    ax0, ax1 = plane_axes
    segs: list[dict] = []
    tol = 1e-10
    for b in hier.blocks.values():
        if b.level == min(hier.levels):
            continue  # 最粗级别块没有“向粗层过渡”的接缝
        if hier.domain.ndim == 3:
            normal = 3 - ax0 - ax1
            lo3, hi3 = b.physical_bounds(hier.domain)
            zn = float(slice_coord[normal])
            if not (hi3[normal] + tol >= zn >= lo3[normal] - tol):
                continue
        lo, hi = b.physical_bounds(hier.domain)
        # 找该细块在粗一级的宿主块（用于标注接缝两侧级别）
        host = next((q for q in hier.blocks.values()
                     if q.level == b.level - 1
                     and np.all(np.asarray(q.lower) * hier.domain.refinement
                                <= np.asarray(b.lower))
                     and np.all((np.asarray(q.lower) + np.asarray(q.ncells))
                                * hier.domain.refinement
                                >= np.asarray(b.lower) + np.asarray(b.ncells))),
                    None)
        host_id = None if host is None else host.block_id
        edges = (
            (ax0, lo[ax0], lo[ax1], hi[ax1]),
            (ax0, hi[ax0], lo[ax1], hi[ax1]),
            (ax1, lo[ax1], lo[ax0], hi[ax0]),
            (ax1, hi[ax1], lo[ax0], hi[ax0]),
        )
        for axis, value, elo, ehi in edges:
            segs.append({"axis": axis, "value": float(value),
                         "lo": float(elo), "hi": float(ehi),
                         "levels": (b.level - 1, b.level),
                         "block_ids": (host_id, b.block_id)})
    return segs


def render_slice(hier: Hierarchy, *, resolution: int = 320,
                 plane_axes: tuple[int, int] = (0, 1),
                 slice_coord: np.ndarray | None = None,
                 chunk_rows: int = 64,
                 with_provenance: bool = True) -> RenderResult:
    """对 2D 层级或 3D 层级的一个切片做真实层级求值渲染。"""
    domain: Domain = hier.domain
    if domain.ndim == 2:
        plane_axes = (0, 1)
        slice_coord = np.zeros(0)
    elif slice_coord is None:
        slice_coord = np.asarray(domain.origin) + 0.5 * np.asarray(domain.extent)
    ax0, ax1 = plane_axes
    o = np.asarray(domain.origin)
    e = np.asarray(domain.extent)
    nx = ny = resolution
    xs = np.linspace(o[ax0], o[ax0] + e[ax0], nx)
    ys = np.linspace(o[ax1], o[ax1] + e[ax1], ny)
    image = np.full((ny, nx), np.nan)
    prov_grid = np.full((ny, nx), -1, dtype=np.int64) if with_provenance else None
    level_grid = np.full((ny, nx), -1, dtype=np.int64)
    peak = 0

    for row_start in range(0, ny, chunk_rows):
        row_end = min(row_start + chunk_rows, ny)
        yy, xx = np.meshgrid(ys[row_start:row_end], xs, indexing="ij")
        pts = np.empty((row_end - row_start, nx, domain.ndim))
        if domain.ndim == 2:
            pts[..., 0] = xx
            pts[..., 1] = yy
        else:
            pts[:] = slice_coord
            pts[..., ax0] = xx
            pts[..., ax1] = yy
        flat = pts.reshape(-1, domain.ndim)
        if with_provenance:
            vals, provs = hier.evaluate(flat, provenance=True)
            block_ids = np.asarray(
                [-1 if p.block_id is None else p.block_id for p in provs])
            levels = np.asarray([p.level for p in provs])
            prov_grid[row_start:row_end, :] = block_ids.reshape(
                row_end - row_start, nx)
            level_grid[row_start:row_end, :] = levels.reshape(
                row_end - row_start, nx)
        else:
            vals = hier.evaluate(flat)
            # 无 provenance 时用 finest_block 单独补级别网格（视窗需要）
            lg = np.full(len(flat), -1, dtype=np.int64)
            for k, pnt in enumerate(flat):
                fb = hier.finest_block(pnt)
                if fb is not None:
                    lg[k] = fb.level
            level_grid[row_start:row_end, :] = lg.reshape(
                row_end - row_start, nx)
        image[row_start:row_end, :] = vals.reshape(row_end - row_start, nx)
        peak = max(peak, flat.nbytes)

    return RenderResult(
        image=image, xs=xs, ys=ys,
        block_grid=_block_rects(hier, plane_axes,
                                np.asarray(slice_coord, dtype=np.float64)),
        seam_segments=_seam_segments(hier, plane_axes,
                                     np.asarray(slice_coord, dtype=np.float64)),
        provenance_grid=prov_grid,
        level_grid=level_grid,
        peak_buffer_bytes=int(peak),
        chunk_rows=chunk_rows)


def level_color_map(level_grid: np.ndarray) -> np.ndarray:
    """把“实际取样级别”网格转成 RGBA 覆盖图，用于展示有效网格而非按块涂色。"""
    cmap = np.array([
        [0.27, 0.42, 0.82],   # L0 蓝
        [0.20, 0.67, 0.54],   # L1 绿
        [0.92, 0.62, 0.18],   # L2 橙
        [0.86, 0.34, 0.34],   # L3 红
        [0.55, 0.38, 0.78],   # L4 紫
    ])
    rgba = np.zeros(level_grid.shape + (4,))
    for lvl in np.unique(level_grid):
        if lvl < 0:
            continue
        color = cmap[int(lvl) % len(cmap)]
        mask = level_grid == lvl
        rgba[mask] = np.r_[color, 0.35]
    return rgba


def sampling_error_image(hier: Hierarchy, field,
                         resolution: int = 320) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """渲染误差图：层级求值结果与解析场点值之差（核对取样误差）。"""
    res = render_slice(hier, resolution=resolution, with_provenance=False)
    xx, yy = np.meshgrid(res.xs, res.ys)
    if hier.domain.ndim == 2:
        coords = np.stack([xx, yy], axis=-1)
    else:
        coords = np.stack([xx, yy], axis=-1)  # 2D 切片误差
    truth = field.node_value(coords)
    return res.image - truth, res.xs, res.ys
