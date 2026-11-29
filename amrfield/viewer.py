"""层级场科学绘制视窗（PySide6 + Matplotlib 嵌入画布）。

控件全部由 amrfield 内核驱动：切换布局/语义/策略后由 builder 重建层级，
内核诊断失败（重叠、空洞、对齐等）以红色诊断面板反馈回本视窗，而不是弹窗吞掉。
视窗支持：层级切换、采样点移动（点击或方向键）、有效网格/接缝叠加、
误差图、积分与内存/有效样本运行期统计、单点来源追踪。
"""

from __future__ import annotations

import sys

import numpy as np

from .builder import LAYOUTS, build_layout
from .diagnostics import Severity, coverage_summary
from .fields import (GaussianField, QuadraticField, Semantics, TrigField)
from .geometry import Domain
from .render import level_color_map, render_slice

# Qt/Matplotlib 后端在模块级按需导入：无显示环境下仍可只使用 ViewerController。
try:
    import matplotlib
    from matplotlib import font_manager
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PySide6 import QtCore, QtGui, QtWidgets

    def _register_cjk_font() -> None:
        """注册用户目录下的 Noto Sans CJK，避免图内中文方块（缺失则忽略）。"""
        import os
        candidates = [
            os.path.expanduser("~/.fonts/NotoSansSC.otf"),
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]
        for path in candidates:
            if os.path.exists(path):
                try:
                    font_manager.fontManager.addfont(path)
                    name = font_manager.FontProperties(fname=path).get_name()
                    matplotlib.rcParams["font.sans-serif"] = [
                        name, "DejaVu Sans"]
                    matplotlib.rcParams["axes.unicode_minus"] = False
                    return
                except Exception:
                    continue

    _register_cjk_font()
    _QT_AVAILABLE = True
except Exception:  # pragma: no cover - 无图形库环境
    _QT_AVAILABLE = False
    FigureCanvasQTAgg = Figure = None
    QtCore = QtGui = QtWidgets = None

FIELDS = {"trig": TrigField, "gaussian": GaussianField,
          "quadratic": QuadraticField}


def _sample_names() -> list[str]:
    try:
        from .config import sample_paths
        return list(sample_paths())
    except Exception:
        return []


def make_field(name: str, ndim: int):
    if name == "trig":
        return TrigField(ndim)
    if name == "gaussian":
        return GaussianField(ndim)
    if name == "quadratic":
        return QuadraticField(ndim)
    raise ValueError(f"未知解析场 {name}")


class ViewerController:
    """纯内核侧控制器：不依赖 Qt，便于无头测试与脚本复用。"""

    def __init__(self, ndim: int = 2, base: int = 8):
        self.ndim = ndim
        self.domain = Domain.square(base=base) if ndim == 2 else Domain.cube(base=base)
        self.layout_name = "nested_center"
        self.field_name = "trig"
        self.semantics = Semantics.CELL_AVERAGE
        self.policy = "fine_cover"
        self.resolution = 256
        self.ghost = 1
        self.sample_point = np.asarray(
            self.domain.origin) + 0.25 * np.asarray(self.domain.extent)
        self.hier = None
        self.findings = []
        self.last_error: str | None = None
        self.sample_name: str | None = None
        self.rebuild()

    def rebuild(self) -> None:
        """由当前控件状态重建层级；任何内核失败都记录到 last_error。

        若设置了 sample_name，则通过 config.load_sample + build_from_config
        构造，保证视窗样例与命令/维护器使用同一加载接口。
        """
        self.last_error = None
        try:
            if self.sample_name:
                from .config import build_from_config, load_sample
                cfg = load_sample(self.sample_name)
                self.hier, self.findings = build_from_config(cfg)
                self.field = cfg.make_field()
                self.semantics = cfg.semantics
                self.policy = cfg.policy
                return
            field = make_field(self.field_name, self.ndim)
            self.hier, self.findings = build_layout(
                self.layout_name, field, self.domain, self.semantics,
                ghost=self.ghost, policy=self.policy, strict=False)
            self.field = field
        except Exception as exc:  # 内核失败反馈回视窗
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.hier = None
            self.findings = []

    def load_sample(self, name: str) -> None:
        """切换到某份样例配置（与 CLI --sample 同一来源）。"""
        self.sample_name = name
        self.rebuild()

    def use_builtin(self) -> None:
        self.sample_name = None
        self.rebuild()

    def render(self):
        if self.hier is None:
            return None
        return render_slice(self.hier, resolution=self.resolution,
                            with_provenance=True)

    def metrics(self) -> dict:
        if self.hier is None:
            return {"error": self.last_error or "层级未构造"}
        from .diagnostics import overlap_convention, seam_quantities
        integ = self.hier.integrate()
        seam = self.hier.seam_error(field=self.field)
        seam_diag = seam_quantities(self.domain,
                                    list(self.hier.blocks.values()),
                                    self.semantics)
        atom_integral = float(sum(
            lc.integral for lc in self.hier.leaf_partition()))
        point_err = self.hier.reconstruction_error_on_points(self.field)
        mem = self.hier.memory_bytes()
        dof = self.hier.effective_sample_count()
        cov = coverage_summary(self.domain,
                               list(self.hier.blocks.values()))
        conv = overlap_convention(self.domain,
                                  list(self.hier.blocks.values()))
        eff = self.hier.effective_coverage()
        cls = self.hier.output_classification()
        prov = self.hier.provenance_at(self.sample_point)
        # 解析积分参照（全域）
        lo = np.asarray(self.domain.origin)
        hi = lo + np.asarray(self.domain.extent)
        analytic = float(np.sum(self.field.integral_box(lo[None, :], hi[None, :])))
        return {
            "integral_leaf": integ["leaf"],
            "integral_atom": atom_integral,
            "integral_blend": integ["blend"],
            "integral_naive_double_count": integ["naive_sum"],
            "integral_analytic_reference": analytic,
            "integral_leaf_vs_analytic_abs_err":
                abs(integ["leaf"] - analytic),
            "integral_double_count_excess":
                integ["naive_sum"] - integ["leaf"],
            "seam_rms": seam.get("seam_rms", 0.0),
            "seam_max_abs": seam.get("seam_max_abs", 0.0),
            "seam_pairs": seam.get("seam_pairs", 0),
            "seam_diag": seam_diag,
            "sample_rms_error": seam.get("sample_rms_error"),
            "sample_max_abs_error": seam.get("sample_max_abs_error"),
            "point_rms_error": point_err["point_rms_error"],
            "point_max_abs_error": point_err["point_max_abs_error"],
            "memory": mem,
            "dof": dof,
            "coverage": cov,
            "effective_coverage": eff,
            "classification": cls,
            "overlap_convention": conv,
            "stats": dict(self.hier.stats),
            "provenance": prov,
        }


def _fmt(v):
    return "n/a" if v is None else f"{v:.3e}"


if _QT_AVAILABLE:
    class MainWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("自适应层级网格场绘制器 — AMR Field Viewer")
            self.ctrl = ViewerController(ndim=2)
            self._build_ui()
            self._wire()
            self.refresh_all()

        def _build_ui(self):
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            root = QtWidgets.QHBoxLayout(central)

            # 左侧控件面板
            side = QtWidgets.QVBoxLayout()
            form = QtWidgets.QFormLayout()
            self.sample_box = QtWidgets.QComboBox()
            self.sample_box.addItems(["(内置布局)"] + sorted(_sample_names()))
            self.layout_box = QtWidgets.QComboBox()
            self.layout_box.addItems(LAYOUTS)
            self.layout_box.setCurrentText(self.ctrl.layout_name)
            self.field_box = QtWidgets.QComboBox()
            self.field_box.addItems(list(FIELDS))
            self.sem_box = QtWidgets.QComboBox()
            self.sem_box.addItems([s.value for s in Semantics])
            self.policy_box = QtWidgets.QComboBox()
            self.policy_box.addItems(["fine_cover", "conservative"])
            self.res_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.res_slider.setRange(64, 640)
            self.res_slider.setValue(self.ctrl.resolution)
            self.grid_chk = QtWidgets.QCheckBox("显示有效块网格")
            self.grid_chk.setChecked(True)
            self.seam_chk = QtWidgets.QCheckBox("显示跨层接缝")
            self.seam_chk.setChecked(True)
            self.level_chk = QtWidgets.QCheckBox("级别着色（实际取样级别）")
            self.level_chk.setChecked(False)
            self.err_chk = QtWidgets.QCheckBox("误差图（层级值 − 解析真值）")
            self.err_chk.setChecked(False)
            form.addRow("样例配置", self.sample_box)
            form.addRow("细化布局", self.layout_box)
            form.addRow("解析场", self.field_box)
            form.addRow("数据语义", self.sem_box)
            form.addRow("跨层策略", self.policy_box)
            form.addRow("图像分辨率", self.res_slider)
            side.addLayout(form)
            for w in (self.grid_chk, self.seam_chk, self.level_chk,
                      self.err_chk):
                side.addWidget(w)

            move_box = QtWidgets.QGroupBox("采样点移动（步长 h_top/4）")
            mv = QtWidgets.QGridLayout(move_box)
            self.btn_up = QtWidgets.QPushButton("↑ y")
            self.btn_down = QtWidgets.QPushButton("↓ y")
            self.btn_left = QtWidgets.QPushButton("← x")
            self.btn_right = QtWidgets.QPushButton("→ x")
            mv.addWidget(self.btn_up, 0, 1)
            mv.addWidget(self.btn_left, 1, 0)
            mv.addWidget(self.btn_right, 1, 2)
            mv.addWidget(self.btn_down, 2, 1)
            side.addWidget(move_box)

            self.level_filter = QtWidgets.QListWidget()
            self.level_filter.setSelectionMode(
                QtWidgets.QAbstractItemView.MultiSelection)
            side.addWidget(QtWidgets.QLabel("层级切换（高亮级别，多选）"))
            side.addWidget(self.level_filter)

            self.diag_view = QtWidgets.QPlainTextEdit()
            self.diag_view.setReadOnly(True)
            side.addWidget(QtWidgets.QLabel("内核诊断 / 失败反馈"))
            side.addWidget(self.diag_view, 1)
            self.metrics_view = QtWidgets.QPlainTextEdit()
            self.metrics_view.setReadOnly(True)
            side.addWidget(QtWidgets.QLabel("运行期度量（内存/样本/积分/接缝）"))
            side.addWidget(self.metrics_view, 1)
            root.addLayout(side, 0)

            # 右侧 Matplotlib 画布
            self.figure = Figure(figsize=(7.5, 6.5))
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.ax = self.figure.add_subplot(111)
            root.addWidget(self.canvas, 1)
            self.statusBar().showMessage("就绪")
            self._mpl_cid = self.canvas.mpl_connect(
                "button_press_event", self._on_canvas_click)

        def _wire(self):
            self.sample_box.currentTextChanged.connect(self._on_sample)
            self.layout_box.currentTextChanged.connect(self._on_layout)
            self.field_box.currentTextChanged.connect(self._on_field)
            self.sem_box.currentTextChanged.connect(self._on_semantics)
            self.policy_box.currentTextChanged.connect(self._on_policy)
            self.res_slider.valueChanged.connect(self._on_resolution)
            self.grid_chk.toggled.connect(self.refresh_image)
            self.seam_chk.toggled.connect(self.refresh_image)
            self.level_chk.toggled.connect(self.refresh_image)
            self.err_chk.toggled.connect(self.refresh_image)
            self.btn_up.clicked.connect(lambda: self._move_point(1, 1))
            self.btn_down.clicked.connect(lambda: self._move_point(1, -1))
            self.btn_right.clicked.connect(lambda: self._move_point(0, 1))
            self.btn_left.clicked.connect(lambda: self._move_point(0, -1))

        # ------------------------------------------------------ 控件回调
        def _on_sample(self, name):
            if name.startswith("("):
                self.ctrl.use_builtin()
            else:
                self.ctrl.load_sample(name)
                # 同步控件到样例配置，避免界面显示与实际层级不一致
                if self.ctrl.hier is not None:
                    box = self.layout_box
                    box.blockSignals(True)
                    if self.ctrl.layout_name in LAYOUTS:
                        box.setCurrentText(self.ctrl.layout_name)
                    box.blockSignals(False)
                    sem = self.sem_box
                    sem.blockSignals(True)
                    sem.setCurrentText(self.ctrl.semantics.value)
                    sem.blockSignals(False)
                    pol = self.policy_box
                    pol.blockSignals(True)
                    pol.setCurrentText(self.ctrl.policy)
                    pol.blockSignals(False)
            self.refresh_all()

        def _on_layout(self, name):
            self.ctrl.sample_name = None
            self.ctrl.layout_name = name
            self.ctrl.rebuild()
            self.refresh_all()

        def _on_field(self, name):
            self.ctrl.field_name = name
            self.ctrl.rebuild()
            self.refresh_all()

        def _on_semantics(self, value):
            self.ctrl.semantics = Semantics(value)
            if (self.ctrl.semantics == Semantics.NODE
                    and self.ctrl.policy == "conservative"):
                self.ctrl.policy = "fine_cover"
                self.policy_box.setCurrentText("fine_cover")
            self.ctrl.rebuild()
            self.refresh_all()

        def _on_policy(self, value):
            self.ctrl.policy = value
            self.ctrl.rebuild()
            self.refresh_all()

        def _on_resolution(self, value):
            self.ctrl.resolution = int(value)
            self.refresh_image()

        def _move_point(self, axis, direction):
            if self.ctrl.hier is None:
                return
            top = max(self.ctrl.hier.levels)
            step = self.ctrl.domain.level_spacing(top)[axis] / 4.0
            self.ctrl.sample_point[axis] += direction * step
            ext = np.asarray(self.ctrl.domain.extent)[axis]
            org = np.asarray(self.ctrl.domain.origin)[axis]
            self.ctrl.sample_point[axis] = float(
                np.clip(self.ctrl.sample_point[axis], org, org + ext))
            self.refresh_image()
            self.refresh_metrics()

        def _on_canvas_click(self, event):
            if event.inaxes != self.ax or event.xdata is None:
                return
            self.ctrl.sample_point = np.asarray(
                [event.xdata, event.ydata], dtype=np.float64)
            self.refresh_image()
            self.refresh_metrics()

        def keyPressEvent(self, event: QtGui.QKeyEvent):
            key = event.key()
            if key == QtCore.Qt.Key_Up:
                self._move_point(1, 1)
            elif key == QtCore.Qt.Key_Down:
                self._move_point(1, -1)
            elif key == QtCore.Qt.Key_Right:
                self._move_point(0, 1)
            elif key == QtCore.Qt.Key_Left:
                self._move_point(0, -1)
            else:
                super().keyPressEvent(event)

        # ------------------------------------------------------ 刷新
        def refresh_all(self):
            self._refresh_level_filter()
            self.refresh_diagnostics()
            self.refresh_image()
            self.refresh_metrics()

        def _refresh_level_filter(self):
            self.level_filter.clear()
            if self.ctrl.hier is None:
                return
            for lvl in self.ctrl.hier.levels:
                item = QtWidgets.QListWidgetItem(f"Level {lvl}")
                item.setSelected(True)
                self.level_filter.addItem(item)

        def refresh_diagnostics(self):
            if self.ctrl.last_error:
                self.diag_view.setStyleSheet(
                    "color: #b00020; font-weight: bold;")
                self.diag_view.setPlainText(
                    f"内核构造失败：{self.ctrl.last_error}")
                return
            self.diag_view.setStyleSheet("")
            if not self.ctrl.findings:
                self.diag_view.setPlainText("无诊断问题：同级无重叠、无空洞、"
                                            "对齐与嵌套合法、幽灵未参与求值。")
                return
            lines = []
            for f in self.ctrl.findings:
                lines.append(f.format())
            has_error = any(f.severity == Severity.ERROR
                            for f in self.ctrl.findings)
            self.diag_view.setStyleSheet(
                "color: #b00020;" if has_error else "color: #9a6a00;")
            self.diag_view.setPlainText("\n".join(lines))

        def refresh_image(self):
            # 清掉上一次的颜色条坐标轴，避免多次刷新叠加出错位色条
            for extra in list(self.figure.axes):
                if extra is not self.ax:
                    self.figure.delaxes(extra)
            self.ax.clear()
            res = self.ctrl.render()
            if res is None:
                self.ax.set_title("层级构造失败，见诊断面板")
                self.canvas.draw_idle()
                return
            if self.err_chk.isChecked():
                truth = self.ctrl.field.node_value(
                    np.stack(np.meshgrid(res.xs, res.ys, indexing="xy"),
                             axis=-1))
                img = res.image - truth
                vmax = float(np.nanmax(np.abs(img))) or 1.0
                im = self.ax.pcolormesh(res.xs, res.ys, img,
                                        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                                        shading="auto")
                self.figure.colorbar(im, ax=self.ax, label="取样误差")
            else:
                im = self.ax.pcolormesh(res.xs, res.ys, res.image,
                                        cmap="viridis", shading="auto")
                self.figure.colorbar(im, ax=self.ax, label="场值")
                if self.level_chk.isChecked():
                    self.ax.imshow(
                        level_color_map(res.level_grid),
                        extent=(res.xs[0], res.xs[-1], res.ys[0], res.ys[-1]),
                        origin="lower", interpolation="nearest", zorder=2)
            selected = set()
            for row in range(self.level_filter.count()):
                if self.level_filter.item(row).isSelected():
                    selected.add(row)
            if self.grid_chk.isChecked():
                for r in res.block_grid:
                    if r["level"] not in selected:
                        continue
                    color = ["#3349c9", "#1f9e77", "#e08a12",
                             "#c94c4c", "#7c5bbf"][r["level"] % 5]
                    self.ax.plot(
                        [r["x0"], r["x1"], r["x1"], r["x0"], r["x0"]],
                        [r["y0"], r["y0"], r["y1"], r["y1"], r["y0"]],
                        color=color, lw=1.4, zorder=3)
                    self.ax.text(r["x0"], r["y1"],
                                 f"L{r['level']}#{r['block_id']}",
                                 fontsize=7, color="white", zorder=4,
                                 va="top")
            if self.seam_chk.isChecked():
                for s in res.seam_segments:
                    if s["axis"] == 0:
                        self.ax.plot([s["value"], s["value"]],
                                     [s["lo"], s["hi"]], "w--", lw=1.0,
                                     zorder=3)
                    else:
                        self.ax.plot([s["lo"], s["hi"]],
                                     [s["value"], s["value"]], "w--",
                                     lw=1.0, zorder=3)
            sp = self.ctrl.sample_point
            self.ax.plot(sp[0], sp[1], "o", ms=9,
                         markerfacecolor="none", markeredgecolor="red",
                         markeredgewidth=1.8, zorder=5)
            self.ax.set_xlabel("x")
            self.ax.set_ylabel("y")
            self.ax.set_aspect("equal")
            name = self.ctrl.sample_name or self.ctrl.layout_name
            self.ax.set_title(
                f"{name} | {self.ctrl.semantics.value} | "
                f"{self.ctrl.policy} | 峰值缓冲 {res.peak_buffer_bytes} B")
            self.figure.tight_layout()
            self.canvas.draw_idle()

        def refresh_metrics(self):
            m = self.ctrl.metrics()
            if "error" in m:
                self.metrics_view.setPlainText(m["error"])
                return
            p = m["provenance"]
            mem = m["memory"]
            dof = m["dof"]
            cov = m["coverage"]
            eff = m["effective_coverage"]
            cls = m["classification"]
            conv = m["overlap_convention"]
            sd = m["seam_diag"]
            lines = [
                "== 采样点来源 ==",
                p.describe(),
                "",
                "== 跨层积分量（粗/细重复采样核对） ==",
                f"叶子积分(细覆盖基准) : {m['integral_leaf']:.8f}",
                f"体积权重原子积分     : {m['integral_atom']:.8f}",
                f"保守重构积分         : {m['integral_blend']:.8f}",
                f"朴素全块求和(重复计) : {m['integral_naive_double_count']:.8f}",
                f"解析积分参照         : {m['integral_analytic_reference']:.8f}",
                f"叶子-解析 绝对误差   : {m['integral_leaf_vs_analytic_abs_err']:.3e}",
                f"重复计数超额(应>0示警): {m['integral_double_count_excess']:.3e}",
                "",
                "== 接缝与取样误差 ==",
                f"接缝求值路径 RMS/最大: {m['seam_rms']:.3e} / {m['seam_max_abs']:.3e}"
                f"（{m['seam_pairs']} 对）",
                f"接缝诊断路径 RMS/最大: {sd['seam_rms']:.3e} / "
                f"{sd['seam_max_abs']:.3e}（{sd['seam_pairs']} 对，"
                f"容差内={sd['seam_within_tolerance']}）",
                f"取样 RMS / 最大误差  : "
                f"{_fmt(m['sample_rms_error'])} / {_fmt(m['sample_max_abs_error'])}",
                f"随机点重构 RMS/最大  : "
                f"{m['point_rms_error']:.3e} / {m['point_max_abs_error']:.3e}",
                "",
                "== 有效覆盖与输出分类 ==",
                f"有效覆盖率(体积)     : {eff['volume_fraction']:.4f}",
                f"有效覆盖率(探测点)   : {eff['point_fraction']:.4f}",
                f"空洞体积分数         : {eff['hole_volume_fraction']:.4f}",
                f"真采样 / 父块占位    : {cls['true_samples']} / "
                f"{cls['parent_placeholders']}（幽灵 {cls['ghost_cells']} 排除）",
                f"细粗重叠约定         : 细块={conv['fine_blocks']} "
                f"嵌套={conv['nested_fine_blocks']} "
                f"悬空={conv['unsupported_fine_blocks']} "
                f"体积分数={conv['overlap_volume_fraction']:.4f} "
                f"符合={conv['convention_ok']}",
                "",
                "== 内存与有效样本（运行期可测，稠密化为参照） ==",
                f"内部驻留内存         : {mem['interior_bytes']} B",
                f"幽灵内存(不计入有效) : {mem['ghost_bytes']} B",
                f"实际总驻留           : {mem['total_resident_bytes']} B",
                f"若全转最高分辨率稠密 : {mem['dense_top_level_bytes']} B",
                f"相对稠密节省(内部)   : {mem['saving_vs_dense']} B",
                f"有效 DOF / 稠密 DOF  : {dof['effective_dof']} / "
                f"{dof['dense_top_level_dof']}（幽灵 {dof['ghost_dof_excluded']} 已排除）",
                f"最细级别覆盖率       : {cov['coverage_fraction']:.4f}",
                "",
                "== 求值统计 ==",
                f"细层取样 {m['stats']['fine_samples']} | "
                f"保守混合 {m['stats']['blend_samples']} | "
                f"空洞 {m['stats']['hole_points']} | "
                f"域外 {m['stats']['outside_points']}",
            ]
            self.metrics_view.setPlainText("\n".join(lines))


def launch_gui(argv: list[str] | None = None) -> int:
    """启动原生科学绘制视窗。返回进程退出码。"""
    if not _QT_AVAILABLE:
        raise RuntimeError(
            "未找到 PySide6/Qt 图形运行库，无法启动原生视窗；"
            "可使用 ViewerController 做无头计算，或安装系统 Qt 依赖。")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv or [])
    win = MainWindow()
    win.resize(1380, 860)
    win.show()
    return app.exec()


def main() -> int:
    return launch_gui(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
