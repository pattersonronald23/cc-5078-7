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
```

## 二、视窗能做什么

- **层级切换**：左侧多选列表高亮/隐藏指定级别块。
- **移动采样点**：方向键、四个方向按钮，或直接在图上点击；红圈标记当前点。
- **结果区呈现有效网格与插值接缝**：白线为有效块边界，红色虚线为粗细层接缝，
  半透明彩色覆盖为“该像素实际取样级别”。
- **可切换**：细化布局、解析场、数据语义（节点/单元平均）、跨层策略、分辨率、
  级别着色、误差图。
- **内核驱动控件、失败反馈回视窗**：选择 `overlap_same_level` / `hole` 等故障
  布局时，内核诊断以红色文本显示在诊断面板，而不是弹窗吞掉。
- **度量面板**：采样点来源、跨层积分（叶子/朴素重复求和/解析参照）、接缝误差、
  取样与重构误差、内存与有效 DOF（含稠密化对照）、求值统计。

## 三、核心语义（对应硬性要求）

| 主题 | 处理方式 |
|------|----------|
| 数据语义 | 构造层级时一次性声明 `NODE` 或 `CELL_AVERAGE`，求值/插值/积分全程不混用 |
| 粗细重复采样 | `fine_cover`：细层覆盖区只取细层，粗层贡献显式扣除；`conservative`（仅单元平均）：粗层按未覆盖面积分数保守混合 |
| 细层不重复累加 | `leaf_cells()` 剔除被细化覆盖的粗单元；`integrate()['leaf']` 为基准，`naive_sum` 展示重复计数错误 |
| 幽灵单元 | 单独存放 `ghost_data`，求值与积分只读内部数据，幽灵 DOF 单独统计且不计入有效样本 |
| 坐标/间距/边界 | 共享原点；`h_l=extent/(N0·r^l)`；单元半开、域上界闭合归最后单元；块下界须对齐粗网格 |
| 同级重叠/空洞 | `diagnostics` 结构化报 `SAME_LEVEL_OVERLAP`/`HOLE` 等，不靠数组顺序随机选值 |
| 连续 vs 守恒 | NODE 用 d 线性插值（接缝共享节点差为 0）；CELL_AVERAGE 用面积加权守恒混合，二者不混用 |
| 真实层级求值 | 像素经 `Hierarchy.evaluate` 分块求值，峰值缓冲由 `chunk_rows` 限定，可测 `peak_buffer_bytes` |
| 来源追踪 | `provenance_at(point)` 返回级别、块 id、局部索引、混合贡献、是否空洞/域外 |

## 四、解析场与布局

- 解析场（节点真值 + 可积单元平均成对提供）：`TrigField`、`GaussianField`、
  `QuadraticField`；高斯/二次场的单元平均用解析积分，不是节点简单平均。
- 布局：`uniform_coarse`、`nested_corner`、`nested_center`、`two_islands`、
  `multi_level_chain`、`annulus`，以及两个故意故障布局
  `overlap_same_level`（同级重叠）、`hole`（数据空洞）。

## 五、验证

```bash
python3 -m pytest tests/test_amrfield.py -v   # 36 项，覆盖几何/语义/守恒/诊断/渲染/内存
```

核对内容包括：叶子积分与解析积分一致、朴素求和的重复计数超额为正、保守混合积分
恒等于叶子积分、接缝误差随细化收敛、空洞返回 NaN 且被诊断、幽灵被排除在有效
DOF 外、分块渲染峰值缓冲有界、相对最高分辨率稠密化的内存节省为正。

## 六、模块结构

```
amrfield/
  geometry.py    域/级别间距/块坐标/边界归属/2:1 嵌套
  fields.py      解析场：节点真值与解析单元平均
  hierarchy.py   块容器、有效样本选择、跨层求值、守恒混合、积分、运行期统计
  diagnostics.py 同级重叠/空洞/越界/对齐/幽灵/嵌套/级别跳跃诊断
  builder.py     解析场驱动的多种细化布局（含故障布局）
  render.py      分块真实切片/体图像、接缝与有效网格叠加
  viewer.py      ViewerController（无头可测）+ MainWindow（PySide6 视窗）
run_viewer.py    CLI：--gui 启动界面 / --headless 出报告
tests/           pytest 验证套件
```
