"""用解析场生成不同细化布局的层级块数据。

所有数据都在块自身级别上按声明语义直接从解析场取样：
- NODE：块角/内部节点坐标上的点值；
- CELL_AVERAGE：每个单元盒子上的解析积分平均（不是节点平均）。
幽灵单元单独填充并存放，构造的层级在求值时只读取内部数据。
"""

from __future__ import annotations

import numpy as np

from .diagnostics import Finding, Severity, diagnose
from .fields import AnalyticField, Semantics
from .geometry import Domain
from .hierarchy import Block, Hierarchy, HierarchyError

LAYOUTS = (
    "uniform_coarse",
    "nested_corner",
    "nested_center",
    "two_islands",
    "multi_level_chain",
    "annulus",
    "overlap_same_level",   # 故意故障：同级重叠
    "hole",                 # 故意故障：数据空洞
)


def _sample_block(field: AnalyticField, domain: Domain, level: int,
                  lower: tuple[int, ...], ncells: tuple[int, ...],
                  semantics: Semantics, ghost: int
                  ) -> tuple[np.ndarray, np.ndarray | None]:
    lower_a = np.asarray(lower)
    n_a = np.asarray(ncells)
    h = domain.level_spacing(level)
    origin = np.asarray(domain.origin)
    if semantics == Semantics.NODE:
        local = np.indices(tuple(n_a + 1)).reshape(domain.ndim, -1).T
        coords = origin + (lower_a + local) * h
        interior = field.node_value(coords).reshape(tuple(n_a + 1))
        if ghost == 0:
            return interior, None
        g_shape = tuple(n + 1 + 2 * ghost for n in n_a)
        g_local = np.indices(g_shape).reshape(domain.ndim, -1).T - ghost
        g_coords = origin + (lower_a + g_local) * h
        # 域外幽灵仍按解析延拓（周期外推）填充，仅作边界插值用途。
        ghost_data = field.node_value(g_coords).reshape(g_shape)
        ghost_data[tuple(slice(ghost, ghost + s)
                         for s in interior.shape)] = interior
        return interior, ghost_data

    local = np.indices(tuple(n_a)).reshape(domain.ndim, -1).T
    global_g = lower_a + local
    lowers = origin + global_g * h
    uppers = lowers + h
    interior = field.cell_average(lowers, uppers).reshape(tuple(n_a))
    if ghost == 0:
        return interior, None
    g_shape = tuple(n + 2 * ghost for n in n_a)
    g_local = np.indices(g_shape).reshape(domain.ndim, -1).T - ghost
    g_global = lower_a + g_local
    g_lo = origin + g_global * h
    g_hi = g_lo + h
    ghost_data = field.cell_average(g_lo, g_hi).reshape(g_shape)
    ghost_data[tuple(slice(ghost, ghost + s)
                     for s in interior.shape)] = interior
    return interior, ghost_data


def _make_block(bid: int, field: AnalyticField, domain: Domain,
                level: int, lower: tuple[int, ...],
                ncells: tuple[int, ...], semantics: Semantics,
                ghost: int, label: str = "") -> Block:
    data, ghost_data = _sample_block(
        field, domain, level, lower, ncells, semantics, ghost)
    return Block(bid, level, tuple(lower), tuple(ncells), data,
                 semantics, ghost_cells=ghost, ghost_data=ghost_data,
                 label=label or f"L{level}-b{bid}")


def _layout_spec(name: str, domain: Domain) -> list[tuple[int, tuple, tuple, str]]:
    """返回 (level, lower, ncells, label) 计划列表。

    lower/ncells 都是该级别全局网格上的索引；level-1 块的物理位置为
    lower * h_1 = lower * h_0 / r，因此要占据物理坐标 1/4 处，
    level-1 的 lower 必须是 r * (n0/4) 而不是 n0/4。
    """
    n0 = domain.base_ncells[0]
    r = domain.refinement
    h = n0 // 2          # 半域在 0 级网格上的单元数
    q = n0 // 4          # 四分之一域在 0 级网格上的单元数
    if name == "uniform_coarse":
        return [(0, (0,) * domain.ndim, tuple(n0 for _ in range(domain.ndim)),
                 "coarse-root")]
    if name == "nested_corner":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        fine = (1, (0,) * domain.ndim,
                tuple(r * h for _ in range(domain.ndim)), "fine-corner")
        return [root, fine]
    if name == "nested_center":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        fine = (1, tuple(r * q for _ in range(domain.ndim)),
                tuple(r * h for _ in range(domain.ndim)), "fine-center")
        return [root, fine]
    if name == "two_islands":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        if domain.ndim == 2:
            f1 = (1, (r, r), (r * q, r * q), "island-A")
            f2 = (1, (r * (n0 - q - 1), r * (n0 - q - 1)),
                  (r * q, r * q), "island-B")
        else:
            f1 = (1, (r, r, r), (r * q, r * q, r * q), "island-A")
            f2 = (1, (r * (n0 - q - 1),) * 3,
                  (r * q, r * q, r * q), "island-B")
        return [root, f1, f2]
    if name == "multi_level_chain":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        l1 = (1, (0,) * domain.ndim,
              tuple(r * h for _ in range(domain.ndim)), "L1")
        l2 = (2, (0,) * domain.ndim,
              tuple(r * r * h for _ in range(domain.ndim)), "L2")
        return [root, l1, l2]
    if name == "annulus":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        if domain.ndim != 2:
            raise HierarchyError("annulus 布局仅用于 2D")
        outer = (1, (r * q // 2, r * q // 2),
                 (r * 3 * q, r * 3 * q), "outer")
        inner = (2, (2 * r * q, 2 * r * q),
                 (2 * r * q, 2 * r * q), "inner-hole-region")
        return [root, outer, inner]
    if name == "overlap_same_level":
        root = (0, (0,) * domain.ndim,
                tuple(n0 for _ in range(domain.ndim)), "root")
        if domain.ndim != 2:
            raise HierarchyError("overlap_same_level 布局仅用于 2D")
        f1 = (1, (r * q, r * q), (r * h, r * h), "overlap-A")
        f2 = (1, (r * q + 2 * r, r * q + 2 * r),
              (r * h, r * h), "overlap-B")  # 与 A 物理相交
        return [root, f1, f2]
    if name == "hole":
        # L1 外围补丁覆盖大部分域，仅中心 q×q（0 级尺度）区域无任何块
        if domain.ndim != 2:
            raise HierarchyError("hole 布局仅用于 2D")
        rq, r3q = r * q, r * 3 * q
        specs = [
            (1, (0, 0), (r3q, rq), "patch-bottom"),
            (1, (0, rq), (rq, 2 * rq), "patch-left"),
            (1, (r3q, rq), (rq, 2 * rq), "patch-right"),
            (1, (rq, r3q), (r3q, rq), "patch-top"),
            (1, (rq, rq), (rq, rq), "patch-lower-left"),
            (1, (2 * rq, 2 * rq), (rq, rq), "patch-upper-right"),
        ]
        return specs
    raise HierarchyError(f"未知布局 {name}")


def build_blocks(specs: list[tuple[int, tuple, tuple, str]],
                 field: AnalyticField, domain: Domain,
                 semantics: Semantics = Semantics.CELL_AVERAGE, *,
                 ghost: int = 1, policy: str = "fine_cover",
                 strict: bool = False
                 ) -> tuple[Hierarchy, list[Finding]]:
    """按显式块计划（level, lower, ncells, label）构造层级并诊断。

    样例配置、视窗和测试共用这一入口，保证“配置里的块”与“实际载入的块”
    是同一份数据，不会出现加载接口另起一套解析的分叉。

    块按 (level, lower, ncells, label) 规范化排序后再分配 block_id，使同一组
    块无论以何种文件顺序载入都得到相同的 id 与仲裁结果；这是“两种顺序载入
    结果一致”的前提。
    """
    if field.ndim != domain.ndim:
        raise HierarchyError("field 与 domain 维度不一致")
    ordered = sorted(specs, key=lambda s: (
        int(s[0]), tuple(int(v) for v in s[1]), tuple(int(v) for v in s[2]),
        str(s[3])))
    blocks = [_make_block(i, field, domain, lvl, lo, nc, semantics,
                          ghost, label)
              for i, (lvl, lo, nc, label) in enumerate(ordered)]
    findings = diagnose(domain, semantics, blocks)
    if strict and any(f.severity == Severity.ERROR for f in findings):
        msgs = "; ".join(f.format() for f in findings)
        raise HierarchyError(f"块计划未通过严格校验: {msgs}")
    hierarchy = Hierarchy(domain, semantics, blocks, policy=policy,
                          strict=strict)
    return hierarchy, findings


def build_layout(name: str, field: AnalyticField, domain: Domain,
                 semantics: Semantics = Semantics.CELL_AVERAGE, *,
                 ghost: int = 1, policy: str = "fine_cover",
                 strict: bool = False
                 ) -> tuple[Hierarchy, list[Finding]]:
    """构造内置布局并返回 (hierarchy, diagnostics)。

    strict=False 时故障布局（重叠/空洞）也能构造，诊断结果交给视窗呈现，
    形成“内核驱动控件、失败反馈回视窗”的闭环。
    """
    specs = _layout_spec(name, domain)
    return build_blocks(specs, field, domain, semantics, ghost=ghost,
                        policy=policy, strict=strict)
