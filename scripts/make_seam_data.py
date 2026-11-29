"""生成展示精细层接缝的场数据与图像。

产出：
- samples/derived/seam_focus_fields.npz：在接缝两侧密集取样的场值真值、
  层级求值、接缝坐标与级别来源，供绘图/检查直接读取（真实插值结果，
  不是固定占位数据）。
- docs/images/seam_focus.png：由上述真实层级求值渲染的接缝展示图。

图像由命令重建，文档不直接存放手工图。运行：
    python scripts/make_seam_data.py --outdir docs/images
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from amrfield.diagnostics import seam_quantities
from amrfield.fields import Semantics, TrigField
from amrfield.geometry import Domain
from amrfield.hierarchy import Hierarchy
from amrfield.builder import build_blocks
from amrfield.render import render_slice


def build_seam_hierarchy() -> tuple[Hierarchy, TrigField, Domain]:
    """父块覆盖全[0,1]^2，中心 1/2 边长的细块给出可见接缝。"""
    dom = Domain.square(base=8)
    field = TrigField(2)
    specs = [
        (0, (0, 0), (8, 8), "root"),
        (1, (2, 2), (8, 8), "fine-center"),
        (2, (4, 4), (4, 4), "fine-inner"),
    ]
    hier, _ = build_blocks(specs, field, dom, Semantics.NODE,
                           ghost=1, policy="fine_cover")
    return hier, field, dom


def sample_seam_profile(hier: Hierarchy, field: TrigField
                        ) -> dict[str, np.ndarray]:
    """沿 y=0.5 横切线密集采样，记录真值、层级值、级别与接缝坐标。"""
    xs = np.linspace(0.0, 1.0, 801)
    pts = np.stack([xs, np.full_like(xs, 0.5)], axis=1)
    vals, provs = hier.evaluate(pts, provenance=True)
    truth = field.node_value(pts)
    levels = np.asarray([p.level for p in provs], dtype=np.int64)
    block_ids = np.asarray([-1 if p.block_id is None else p.block_id
                            for p in provs], dtype=np.int64)
    seam = seam_quantities(hier.domain, list(hier.blocks.values()),
                           hier.semantics)
    # 接缝横坐标：粗/细块在 y=0.5 线上交界处（细块左右边）
    seam_xs = []
    for b in hier.blocks.values():
        if b.level == 0:
            continue
        lo, hi = b.physical_bounds(hier.domain)
        if lo[1] - 1e-12 <= 0.5 <= hi[1] + 1e-12:
            seam_xs.extend([float(lo[0]), float(hi[0])])
    return {
        "x": xs, "truth": truth, "hierarchy": vals,
        "abs_error": np.abs(vals - truth), "level": levels,
        "block_id": block_ids,
        "seam_x": np.asarray(sorted(set(seam_xs))),
        "seam_rms": np.asarray([seam["seam_rms"]]),
        "seam_max_abs": np.asarray([seam["seam_max_abs"]]),
    }


def write_image(hier: Hierarchy, outdir: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from amrfield.render import level_color_map

    os.makedirs(outdir, exist_ok=True)
    res = render_slice(hier, resolution=400)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.pcolormesh(res.xs, res.ys, res.image, cmap="viridis",
                       shading="auto")
    ax.imshow(level_color_map(res.level_grid),
              extent=(res.xs[0], res.xs[-1], res.ys[0], res.ys[-1]),
              origin="lower", interpolation="nearest", zorder=2)
    for r in res.block_grid:
        ax.plot([r["x0"], r["x1"], r["x1"], r["x0"], r["x0"]],
                [r["y0"], r["y0"], r["y1"], r["y1"], r["y0"]],
                "w-", lw=1.2, zorder=3)
    for s in res.seam_segments:
        if s["axis"] == 0:
            ax.plot([s["value"], s["value"]], [s["lo"], s["hi"]],
                    "--", color="#ff5050", lw=1.0, zorder=4)
        else:
            ax.plot([s["lo"], s["hi"]], [s["value"], s["value"]],
                    "--", color="#ff5050", lw=1.0, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Fine-level seams (red dashed = coarse/fine interface,\n"
                 "white = active block bounds)")
    fig.colorbar(im, ax=ax, label="field value")
    fig.tight_layout()
    path = os.path.join(outdir, "seam_focus.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="生成接缝展示场数据与图像")
    parser.add_argument("--outdir", default=os.path.join(ROOT, "docs", "images"))
    parser.add_argument("--npz", default=os.path.join(ROOT, "samples",
                                                      "derived",
                                                      "seam_focus_fields.npz"))
    args = parser.parse_args(argv)

    hier, field, _ = build_seam_hierarchy()
    profile = sample_seam_profile(hier, field)
    os.makedirs(os.path.dirname(args.npz), exist_ok=True)
    np.savez(args.npz, **profile)
    img = write_image(hier, args.outdir)
    print(f"接缝场数据: {args.npz}")
    print(f"接缝展示图: {img}")
    print(f"接缝 RMS={float(profile['seam_rms'][0]):.3e} "
          f"最大={float(profile['seam_max_abs'][0]):.3e} "
          f"采样最大误差={float(np.max(profile['abs_error'])):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
