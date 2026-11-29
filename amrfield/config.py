"""层级场样例配置：把“样例文件”与“构造入口”绑定成同一契约。

配置来源只有一处（``samples/*.json``），``load_config`` 做严格校验，
``build_from_config`` 直接把同一份配置交给 builder 构造层级。这样样例
文件、无头命令、视窗与维护脚本共用同一套参数，不再出现“样例写了 A、
加载接口只认 B”的脱节。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from .builder import LAYOUTS, build_layout
from .diagnostics import Finding
from .fields import AnalyticField, GaussianField, QuadraticField, Semantics, TrigField
from .geometry import Domain
from .hierarchy import Hierarchy

_FIELDS = {"trig": TrigField, "gaussian": GaussianField,
           "quadratic": QuadraticField}
_SEMANTICS = {s.value: s for s in Semantics}
_SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "samples")


class ConfigError(ValueError):
    """样例配置缺字段、类型错误或与构造接口不匹配。"""


@dataclass(frozen=True)
class BlockSpec:
    level: int
    lower: tuple[int, ...]
    ncells: tuple[int, ...]
    label: str = ""


@dataclass(frozen=True)
class HierarchyConfig:
    """一份可复现的层级场样例配置。

    layout 与 blocks 二选一：
    - layout：使用 builder 内置布局；
    - blocks：显式块计划（便于构造重叠/乱序载入等核对场景）。
    """

    name: str
    domain: Domain
    field_name: str
    semantics: Semantics
    policy: str = "fine_cover"
    ghost: int = 1
    resolution: int = 320
    layout: str | None = None
    blocks: tuple[BlockSpec, ...] = ()
    field_kwargs: dict[str, Any] = field(default_factory=dict)
    expect_codes: tuple[str, ...] = ()
    expect_convention_ok: bool | None = None

    def make_field(self) -> AnalyticField:
        cls = _FIELDS.get(self.field_name)
        if cls is None:
            raise ConfigError(f"未知解析场 {self.field_name!r}，"
                              f"可选 {sorted(_FIELDS)}")
        return cls(self.domain.ndim, **self.field_kwargs)

    def block_specs(self) -> list[tuple[int, tuple, tuple, str]]:
        if self.blocks:
            return [(b.level, b.lower, b.ncells, b.label) for b in self.blocks]
        if self.layout is None:
            raise ConfigError("配置必须给出 layout 或 blocks")
        from .builder import _layout_spec
        return _layout_spec(self.layout, self.domain)


def _req(obj: dict, key: str, where: str):
    if key not in obj:
        raise ConfigError(f"{where} 缺少字段 {key!r}")
    return obj[key]


def _int_tuple(value, ndim: int, where: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != ndim:
        raise ConfigError(f"{where} 必须是长度 {ndim} 的数组")
    out = tuple(int(v) for v in value)
    if any(v < 0 for v in out):
        raise ConfigError(f"{where} 不能含负数")
    return out


def parse_config(raw: dict, *, name: str = "") -> HierarchyConfig:
    if not isinstance(raw, dict):
        raise ConfigError("配置根节点必须是对象")
    dom_raw = _req(raw, "domain", "配置")
    ndim = int(_req(dom_raw, "ndim", "domain"))
    domain = Domain(
        ndim=ndim,
        origin=tuple(float(v) for v in
                     _req(dom_raw, "origin", "domain")),
        extent=tuple(float(v) for v in
                     _req(dom_raw, "extent", "domain")),
        base_ncells=_int_tuple(_req(dom_raw, "base_ncells", "domain"),
                               ndim, "domain.base_ncells"),
        refinement=int(dom_raw.get("refinement", 2)),
    )
    sem_raw = _req(raw, "semantics", "配置")
    if sem_raw not in _SEMANTICS:
        raise ConfigError(f"未知语义 {sem_raw!r}，可选 {sorted(_SEMANTICS)}")
    semantics = _SEMANTICS[sem_raw]
    policy = raw.get("policy", "fine_cover")
    if policy not in ("fine_cover", "conservative"):
        raise ConfigError(f"未知策略 {policy!r}")
    if policy == "conservative" and semantics != Semantics.CELL_AVERAGE:
        raise ConfigError("conservative 仅适用于 cell_average 语义")
    field_raw = _req(raw, "field", "配置")
    if isinstance(field_raw, str):
        field_name, field_kwargs = field_raw, {}
    elif isinstance(field_raw, dict):
        field_name = _req(field_raw, "type", "field")
        field_kwargs = dict(field_raw.get("kwargs", {}))
    else:
        raise ConfigError("field 必须是字符串或 {type, kwargs}")
    if field_name not in _FIELDS:
        raise ConfigError(f"未知解析场 {field_name!r}，可选 {sorted(_FIELDS)}")
    layout = raw.get("layout")
    if layout is not None and layout not in LAYOUTS:
        raise ConfigError(f"未知布局 {layout!r}，可选 {list(LAYOUTS)}")
    blocks_raw = raw.get("blocks", [])
    if blocks_raw and layout is not None:
        raise ConfigError("layout 与 blocks 只能二选一")
    if not blocks_raw and layout is None:
        raise ConfigError("必须给出 layout 或 blocks")
    blocks = tuple(
        BlockSpec(
            level=int(_req(b, "level", "block")),
            lower=_int_tuple(_req(b, "lower", "block"), ndim, "block.lower"),
            ncells=_int_tuple(_req(b, "ncells", "block"), ndim,
                              "block.ncells"),
            label=str(b.get("label", "")))
        for b in blocks_raw)
    expect = raw.get("expect", {}) or {}
    if not isinstance(expect, dict):
        raise ConfigError("expect 必须是对象")
    expect_codes = tuple(str(c) for c in expect.get("codes", []))
    expect_conv = expect.get("convention_ok", None)
    if expect_conv is not None and not isinstance(expect_conv, bool):
        raise ConfigError("expect.convention_ok 必须是布尔或 null")
    return HierarchyConfig(
        name=name or str(raw.get("name", "unnamed")),
        domain=domain,
        field_name=field_name,
        semantics=semantics,
        policy=policy,
        ghost=int(raw.get("ghost", 1)),
        resolution=int(raw.get("resolution", 320)),
        layout=layout,
        blocks=blocks,
        field_kwargs=field_kwargs,
        expect_codes=expect_codes,
        expect_convention_ok=expect_conv,
    )


def load_config(path: str) -> HierarchyConfig:
    """从 JSON 文件加载并严格校验样例配置。"""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return parse_config(raw, name=str(raw.get("name", os.path.basename(path))))


def sample_paths() -> dict[str, str]:
    """列出内置样例名 → 文件路径。"""
    if not os.path.isdir(_SAMPLE_DIR):
        return {}
    return {os.path.splitext(n)[0]: os.path.join(_SAMPLE_DIR, n)
            for n in sorted(os.listdir(_SAMPLE_DIR)) if n.endswith(".json")}


def load_sample(name: str) -> HierarchyConfig:
    paths = sample_paths()
    if name not in paths:
        raise ConfigError(f"未知样例 {name!r}，可选 {sorted(paths)}")
    return load_config(paths[name])


def build_from_config(cfg: HierarchyConfig, *, strict: bool = False
                      ) -> tuple[Hierarchy, list[Finding]]:
    """按样例配置构造层级；与 build_layout 共用同一套参数语义。"""
    field = cfg.make_field()
    if cfg.blocks:
        from .builder import build_blocks
        return build_blocks(cfg.block_specs(), field, cfg.domain,
                            cfg.semantics, ghost=cfg.ghost,
                            policy=cfg.policy, strict=strict)
    return build_layout(cfg.layout, field, cfg.domain, cfg.semantics,
                        ghost=cfg.ghost, policy=cfg.policy, strict=strict)
