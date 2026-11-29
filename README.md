# 自适应层级网格场绘制器（AMR Field Viewer）

对覆盖同一空间的粗细层级块做**真实层级求值**并生成科学切片/体图像的绘制内核与
交互式视窗。不是“按层级给方块着色”，也**不预先把全场转成最高分辨率稠密网格**；
有效样本选择、内存占用与积分量都在运行期可测并有稠密化参照。

## 一、界面怎样启动

### 方式 A：原生科学视窗（PySide6 + Matplotlib，推荐有显示器时使用）

```bash
# 依赖（无 root 的 PEP668 环境可加 --user --break-system-packages）
python3 -m pip install numpy matplotlib scipy PySide6

# 启动 GUI
python3 run_viewer.py --gui
# 或
python3 -m amrfield.viewer
```

若系统缺少 Qt 运行库（如 `libEGL.so.1`），在 Debian/Ubuntu 上安装：
`sudo apt-get install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libglx0`。

### 方式 B：无头模式（服务器 / CI / 无显示环境，无需 Qt）

```bash
python3 run_viewer.py --headless --all-layouts --outdir amr_output
# 单布局
python3 run_viewer.py --headless --layout nested_center \
        --field gaussian --policy conservative --outdir amr_output
# 按样例配置复现（与视窗、维护器共用同一加载接口）
python3 run_viewer.py --headless --all-samples --outdir amr_output
python3 run_viewer.py --headless --sample multi_level_chain_gaussian \
        --outdir amr_output
```

产出每个布局/语义的 PNG 与 `report.md`（诊断、积分、接缝、内存、有效 DOF）。

### 方式 C：仅内核脚本

```python
from amrfield import Domain, TrigField, Semantics, build_layout, render_slice
dom = Domain.square(base=8)
hier, findings = build_layout("nested_center", TrigField(2), dom,
                              Semantics.CELL_AVERAGE, policy="conservative")
res = render_slice(hier, resolution=256)         # 真实层级求值图像
print(hier.provenance_at((0.5, 0.5)).describe()) # 某点实际来自哪一块
print(hier.integrate(), hier.memory_bytes())
print(hier.effective_coverage())                 # 有效覆盖率（体积/探测点）
print(hier.output_classification())              # 真采样 vs 父块占位 vs 幽灵
```

### 方式 D：样例配置（samples/*.json）

样例文件、视窗与维护器共用同一加载接口 `amrfield.config`，不再各写一套：

```python
from amrfield.config import load_sample, build_from_config
cfg = load_sample("multi_level_chain_gaussian")
hier, findings = build_from_config(cfg)
```

`samples/` 内含干净样例、保守策略多级链样例，以及两份“同一组块、不同载入
顺序”的重叠样例（`overlap_blocks_a_first` / `overlap_blocks_b_first`），用于
验证结果与文件顺序无关。故障样例在配置里用 `expect.codes` 声明预期诊断，
只有“确实报告该错误”才算通过，禁止伪报成功。

## 二、图形入口（视窗能做什么）

命令行仅辅助层级场绘制的无头核对；**图形入口是视窗本身**：

```bash
python3 run_viewer.py --gui      # 等价于 python3 -m amrfield.viewer
```

- **样例配置切换**：左侧“样例配置”下拉直接载入 `samples/*.json`（图形入口）。
- **层级切换**：多选列表高亮/隐藏指定级别块；选择变化会重绘有效网格。
- **移动采样点**：方向键、四个方向按钮，或直接在图上点击；红圈标记当前点。
- **结果区呈现有效网格与插值接缝**：白线为有效块边界，红色虚线为粗细层接缝，
  半透明彩色覆盖为“该像素实际取样级别”。
- **可切换**：细化布局、解析场、数据语义（节点/单元平均）、跨层策略、分辨率、
  级别着色、误差图。
- **内核驱动控件、失败反馈回视窗**：选择 `overlap_same_level` / `hole` 等故障
  布局时，内核诊断以红色文本显示在诊断面板，而不是弹窗吞掉。
- **度量面板**：采样点来源、跨层积分（叶子 / 体积权重原子 / 保守重构 / 朴素
  重复求和 / 解析参照）、接缝两路径数值差、有效覆盖率（体积与探测点）、
  真采样与父块占位分类、细粗重叠约定、内存与有效 DOF、求值统计。

## 三、核心语义（对应硬性要求）

| 主题 | 处理方式 |
|------|----------|
| 数据语义 | 构造层级时一次性声明 `NODE` 或 `CELL_AVERAGE`，求值/插值/积分全程不混用 |
| 粗细重复采样 | `fine_cover`：细层覆盖区只取细层，粗层贡献显式扣除；`conservative`（仅单元平均）：按 `leaf_partition` 的确定性原子仲裁做面积守恒混合 |
| 细层不重复累加 | `leaf_partition()` 把域切为互不重叠的原子单元；`integrate()['leaf']` 与原子积分一致，`naive_sum` 展示重复计数错误 |
| 父块占位 vs 真采样 | `output_classification()` 区分未被细化覆盖的真采样单元与被细块覆盖的父块占位单元；显示不得用占位冒充细采样 |
| 幽灵单元 | 单独存放 `ghost_data`，求值与积分只读内部数据；`GHOST_CONFLICT` 只比较同级别、同一全局单元的幽灵值与邻块真采样，跨级单元盒子不同不判冲突（避免干净嵌套误报） |
| 坐标/间距/边界 | 共享原点；`h_l=extent/(N0·r^l)`；单元半开、域上界闭合归最后单元；块下界须对齐粗网格 |
| 同级重叠/空洞 | `diagnostics` 结构化报 `SAME_LEVEL_OVERLAP`/`HOLE`/`FINE_HOLE` 等；同级仲裁按 `(level, lower, block_id)`，不靠数组顺序 |
| 连续 vs 守恒 | NODE 用 d 线性插值（接缝共享节点差为 0）；CELL_AVERAGE 用面积加权守恒混合，二者不混用 |
| 真实层级求值 | 像素经 `Hierarchy.evaluate` 分块求值，峰值缓冲由 `chunk_rows` 限定，可测 `peak_buffer_bytes` |
| 来源追踪 | `provenance_at(point)` 返回级别、块 id、局部索引、混合贡献、是否空洞/域外 |

## 四、解析场与布局

- 解析场（节点真值 + 可积单元平均成对提供）：`TrigField`、`GaussianField`、
  `QuadraticField`；高斯/二次场的单元平均用解析积分，不是节点简单平均。
- 布局：`uniform_coarse`、`nested_corner`、`nested_center`、`two_islands`、
  `multi_level_chain`、`annulus`，以及两个故意故障布局
  `overlap_same_level`（同级重叠）、`hole`（数据空洞）。

## 五、维护工具（网格约定的可执行检查）

`scripts/` 下的工具只核对、不改数据；任一硬性检查失败即返回非零，禁止伪报。

```bash
# 网格约定维护器：体积权重积分=叶子、保守混合=叶子、接缝两路径一致、
# 幽灵不计入有效样本、父块占位与真采样可分、重叠符合嵌套约定
python3 scripts/amr_maintainer.py --all-samples
python3 scripts/amr_maintainer.py --all-samples --json maint.json

# 细粗层重叠约定：同一组块以正序/逆序载入，分类、积分、求值必须一致
python3 scripts/check_overlap.py

# 生成展示精细层接缝的场数据与图像（真实插值结果，不是占位数据）
python3 scripts/make_seam_data.py --outdir docs/images

# 校验文档图像/数据由实现真实复现：重放层级插值逐点比对，并核对
# 文档引用的有效覆盖率与接缝数值，而不是只检查文件存在
python3 scripts/verify_docs.py            # 或加 --rebuild 重建
```

接缝展示图 `docs/images/seam_focus.png` 由 `make_seam_data.py` 重建；
`docs/headless_out/report.md` 由 `run_viewer.py --headless --all-samples` 生成，
`verify_docs.py` 会核对其中两路径接缝数值与存档逐点插值。

## 六、验证

```bash
python3 -m pytest tests/ -v      # 72 项：内核 + 维护器/约定检查/文档校验
python3 scripts/amr_maintainer.py --all-samples
python3 scripts/check_overlap.py
python3 scripts/verify_docs.py
```

核对内容包括：叶子积分与解析积分一致、体积权重原子积分等于叶子积分、
朴素求和的重复计数超额为正、多级保守混合积分等于叶子积分且点值不重复累加、
接缝两路径数值差一致、父块占位与真采样可区分、幽灵不计入有效样本、
空洞返回 NaN 且被 `HOLE`/`FINE_HOLE` 诊断、有效覆盖率对空洞布局下降、
重叠样例两种载入顺序结果一致、文档接缝数据能被真实插值逐点复现、
分块渲染峰值缓冲有界、相对最高分辨率稠密化的内存节省为正。

## 七、模块结构

```
amrfield/
  geometry.py    域/级别间距/块坐标/边界归属/2:1 嵌套
  fields.py      解析场：节点真值与解析单元平均
  hierarchy.py   块容器、原子叶子划分、跨层求值、守恒混合、积分、覆盖率与分类
  diagnostics.py 同级重叠/空洞/细层空洞/幽灵冲突/嵌套/级别跳跃 + 约定与接缝量
  builder.py     解析场驱动的多种细化布局（含故障布局）；build_blocks 显式块计划
  config.py      samples/*.json 的严格加载与构造入口（视窗/CLI/维护器共用）
  render.py      分块真实切片/体图像、接缝与有效网格叠加
  viewer.py      ViewerController（无头可测）+ MainWindow（PySide6 视窗）
run_viewer.py    CLI：--gui 启动界面 / --headless --sample 出报告
samples/         样例配置（含两份不同载入顺序的重叠样例）与 derived/ 接缝数据
scripts/         amr_maintainer / check_overlap / make_seam_data / verify_docs
docs/            由命令重建的接缝图像与无头报告
tests/           pytest 验证套件（内核 + 维护工具）
```

