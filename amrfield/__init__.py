"""自适应层级网格场（AMR field）绘制内核与科学视窗。

模块划分
--------
- geometry:    域、级别间距、块坐标、单元/节点索引、2:1 嵌套关系
- fields:      解析场，同时给出节点真值与可积的单元平均真值
- hierarchy:   层级块容器、有效样本选择、跨层求值、守恒混合、积分与运行期统计
- diagnostics: 同级重叠、数据空洞、越界、对齐、幽灵单元等结构化诊断
- builder:     用解析场生成多种细化布局（含故意出错的布局）
- render:      真实切片/体图像、接缝与有效网格叠加、分块求值
- viewer:      由本内核驱动的 PySide6 科学绘制视窗
"""

from .geometry import Domain, block_bounds, level_spacing, parent_cell, child_cells
from .fields import TrigField, GaussianField, QuadraticField, Semantics
from .hierarchy import Block, Hierarchy, HierarchyError, Provenance, LeafCell
from .diagnostics import (Finding, Severity, coverage_summary,
                          overlap_convention, seam_quantities)
from .builder import build_layout, build_blocks, LAYOUTS
from .render import render_slice, RenderResult
from .config import (ConfigError, HierarchyConfig, BlockSpec, load_config,
                     load_sample, sample_paths, build_from_config)

__all__ = [
    "Domain",
    "block_bounds",
    "level_spacing",
    "parent_cell",
    "child_cells",
    "TrigField",
    "GaussianField",
    "QuadraticField",
    "Semantics",
    "Block",
    "Hierarchy",
    "HierarchyError",
    "Provenance",
    "LeafCell",
    "Finding",
    "Severity",
    "coverage_summary",
    "overlap_convention",
    "seam_quantities",
    "build_layout",
    "build_blocks",
    "LAYOUTS",
    "render_slice",
    "RenderResult",
    "ConfigError",
    "HierarchyConfig",
    "BlockSpec",
    "load_config",
    "load_sample",
    "sample_paths",
    "build_from_config",
]
