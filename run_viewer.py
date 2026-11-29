"""命令行入口：启动科学视窗，或在无显示环境下产出无头核对报告与图像。

用法
----
启动 GUI（需要显示与 PySide6）：
    python run_viewer.py --gui
    python -m amrfield.viewer

无头模式（服务器/CI，无需显示），输出 PNG 与文本报告：
    python run_viewer.py --headless --layout nested_center --outdir out
    python run_viewer.py --headless --all-layouts --outdir out
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _setup_paths() -> None:
    import site
    # 兼容用户级 pip 安装（PEP668 环境）与 -I 隔离运行。
    user_site = site.getusersitepackages()
    if user_site not in sys.path:
        sys.path.insert(0, user_site)


def run_headless(args) -> int:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    from amrfield.builder import LAYOUTS, build_layout
    from amrfield.diagnostics import coverage_summary
    from amrfield.fields import (GaussianField, QuadraticField, Semantics,
                                 TrigField)
    from amrfield.geometry import Domain
    from amrfield.render import level_color_map, render_slice
    import matplotlib.pyplot as plt

    font_path = os.path.expanduser("~/.fonts/NotoSansSC.otf")
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        matplotlib.rcParams["font.sans-serif"] = [
            font_manager.FontProperties(fname=font_path).get_name(),
            "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False

    os.makedirs(args.outdir, exist_ok=True)
    layouts = LAYOUTS if args.all_layouts else [args.layout]
    report_lines = ["# 层级场无头核对报告", ""]
    dom = Domain.square(base=args.base)
    fields = {"trig": TrigField(2), "gaussian": GaussianField(2),
              "quadratic": QuadraticField(2)}
    field = fields[args.field]

    for name in layouts:
        for semantics in (Semantics.CELL_AVERAGE, Semantics.NODE):
            policy = ("fine_cover" if semantics == Semantics.NODE
                      else args.policy)
            try:
                hier, findings = build_layout(
                    name, field, dom, semantics, ghost=1, policy=policy)
            except Exception as exc:  # 内核失败也写入报告
                report_lines.append(f"## {name} / {semantics.value}: 构造失败 "
                                    f"-> {type(exc).__name__}: {exc}")
                continue
            res = render_slice(hier, resolution=args.resolution)
            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.pcolormesh(res.xs, res.ys, res.image, cmap="viridis",
                               shading="auto")
            ax.imshow(level_color_map(res.level_grid),
                      extent=(res.xs[0], res.xs[-1], res.ys[0], res.ys[-1]),
                      origin="lower", interpolation="nearest", zorder=2)
            for r in res.block_grid:
                ax.plot([r["x0"], r["x1"], r["x1"], r["x0"], r["x0"]],
                        [r["y0"], r["y0"], r["y1"], r["y1"], r["y0"]],
                        "w-", lw=0.8, zorder=3)
            for s in res.seam_segments:
                if s["axis"] == 0:
                    ax.plot([s["value"], s["value"]], [s["lo"], s["hi"]],
                            "r--", lw=0.8, zorder=3)
                else:
                    ax.plot([s["lo"], s["hi"]], [s["value"], s["value"]],
                            "r--", lw=0.8, zorder=3)
            ax.set_aspect("equal")
            ax.set_title(f"{name} | {semantics.value} | {policy}")
            fig.colorbar(im, ax=ax, label="场值")
            fig.tight_layout()
            png = os.path.join(args.outdir, f"{name}_{semantics.value}.png")
            fig.savefig(png, dpi=110)
            plt.close(fig)

            integ = hier.integrate()
            seam = hier.seam_error(field=field)
            mem = hier.memory_bytes()
            dof = hier.effective_sample_count()
            cov = coverage_summary(dom, list(hier.blocks.values()))
            lo = np.asarray(dom.origin)
            hi = lo + np.asarray(dom.extent)
            analytic = float(field.integral_box(lo[None, :], hi[None, :])[0])
            report_lines += [
                f"## {name} / {semantics.value} / {policy}",
                f"- 图像: {png}",
                "- 诊断: " + ("无问题" if not findings else
                             "；".join(f.code for f in findings)),
                f"- 叶子积分={integ['leaf']:.8g}，朴素重复求和="
                f"{integ['naive_sum']:.8g}，解析参照={analytic:.8g}，"
                f"叶子绝对误差={abs(integ['leaf'] - analytic):.3e}",
                f"- 接缝 RMS={seam['seam_rms']:.3e}，"
                f"最大={seam['seam_max_abs']:.3e}（{seam['seam_pairs']} 对）",
                f"- 有效 DOF={dof['effective_dof']}，幽灵 DOF(排除)="
                f"{dof['ghost_dof_excluded']}，稠密参照 DOF="
                f"{dof['dense_top_level_dof']}",
                f"- 内部内存={mem['interior_bytes']}B，稠密参照="
                f"{mem['dense_top_level_bytes']}B，节省="
                f"{mem['saving_vs_dense']}B，最细覆盖率="
                f"{cov['coverage_fraction']:.4f}",
                "",
            ]
    report_path = os.path.join(args.outdir, "report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report_lines))
    print(f"无头报告已写入 {report_path}，图像位于 {args.outdir}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    _setup_paths()
    parser = argparse.ArgumentParser(description="自适应层级网格场绘制器")
    parser.add_argument("--gui", action="store_true",
                        help="启动 PySide6 科学绘制视窗（默认）")
    parser.add_argument("--headless", action="store_true",
                        help="无头模式：渲染 PNG 并输出核对报告")
    parser.add_argument("--layout", default="nested_center",
                        help="细化布局名（见 amrfield.builder.LAYOUTS）")
    parser.add_argument("--all-layouts", action="store_true",
                        help="无头模式下渲染全部布局")
    parser.add_argument("--field", default="trig",
                        choices=["trig", "gaussian", "quadratic"])
    parser.add_argument("--policy", default="fine_cover",
                        choices=["fine_cover", "conservative"])
    parser.add_argument("--base", type=int, default=8, help="0 级网格单元数")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--outdir", default="amr_output")
    args = parser.parse_args(argv)

    if args.headless:
        return run_headless(args)
    # 默认启动 GUI
    from amrfield.viewer import launch_gui
    return launch_gui([])


if __name__ == "__main__":
    raise SystemExit(main())
