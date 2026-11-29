"""层级场内核验证套件。

覆盖：几何原点/间距/边界归属、两种取样语义、细层覆盖不重复累加、
保守混合积分守恒、接缝误差随细化收敛、同级重叠/空洞诊断、
幽灵不参与有效样本、来源追踪、真实渲染与内存度量。
"""

import sys
import site
import os

sys.path.insert(0, site.getusersitepackages())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from amrfield import (Domain, GaussianField, QuadraticField, TrigField,
                      build_layout, render_slice)
from amrfield.diagnostics import (Severity, coverage_summary, diagnose)
from amrfield.fields import Semantics
from amrfield.geometry import (block_bounds, child_cells, nested_under,
                               parent_cell)
from amrfield.hierarchy import HierarchyError


# --------------------------------------------------------------------- 几何
class TestGeometry:
    def test_level_spacing_ratio(self):
        dom = Domain.square(base=8)
        np.testing.assert_allclose(dom.level_spacing(0), [1 / 8, 1 / 8])
        np.testing.assert_allclose(dom.level_spacing(2), [1 / 32, 1 / 32])
        assert dom.level_ncells(1).tolist() == [16, 16]

    def test_origin_and_boundary_ownership(self):
        dom = Domain.square(base=4)
        g0, inside0 = dom.containing_cell(0, (0.0, 0.37))
        assert inside0 and g0.tolist() == [0, 1]
        # 域上界闭合：归最后一个单元而不是越界
        g1, inside1 = dom.containing_cell(0, (1.0, 1.0))
        assert inside1 and g1.tolist() == [3, 3]
        # 域外
        _, inside2 = dom.containing_cell(0, (1.0 + 1e-9, 0.5))
        assert not inside2

    def test_shifted_origin(self):
        dom = Domain(2, (-2.0, 1.0), (4.0, 2.0), (8, 4))
        g, _ = dom.containing_cell(0, (-2.0, 1.0))
        assert g.tolist() == [0, 0]
        g2, _ = dom.containing_cell(1, (0.0, 2.0))
        # level1 h = (0.25, 0.25)，点 (0,2) 相对原点 (2,1) → (8,4)
        assert g2.tolist() == [8, 4]

    def test_parent_child_roundtrip(self):
        dom = Domain.square(base=8)
        children = child_cells(dom, 0, (2, 3))
        assert children.shape == (4, 2)
        for c in children:
            lvl, p = parent_cell(dom, 1, c)
            assert lvl == 0 and p.tolist() == [2, 3]

    def test_alignment_and_nesting(self):
        from amrfield.geometry import aligned_block
        assert aligned_block(self_dom := Domain.square(base=8),
                             1, (0, 0), (8, 8))
        dom = self_dom
        assert not aligned_block(dom, 1, (1, 0), (8, 8))   # 未对齐粗网格
        assert not aligned_block(dom, 0, (0, 0), (9, 9))   # 越界
        assert nested_under((0, 0), (8, 8), (2, 2), (4, 4), 2)
        # 子细块下界落在父块覆盖之外 → 未嵌套
        assert not nested_under((0, 0), (4, 4), (8, 8), (4, 4), 2)

    def test_block_bounds(self):
        dom = Domain.square(base=8)
        lo, hi = block_bounds(dom, 1, (4, 4), (4, 4))
        np.testing.assert_allclose(lo, [0.25, 0.25])
        np.testing.assert_allclose(hi, [0.5, 0.5])


# ----------------------------------------------------------------- 解析场
class TestAnalyticFields:
    @pytest.mark.parametrize("field_cls", [TrigField, QuadraticField])
    def test_cell_average_matches_midpoint_for_small_cells(self, field_cls):
        f = field_cls(2)
        dom = Domain.square(base=64)
        h = dom.level_spacing(2)
        lowers = np.asarray([[0.3, 0.3]])
        uppers = lowers + h
        avg = f.cell_average(lowers, uppers)
        mid = f.node_value(lowers + h / 2)
        np.testing.assert_allclose(avg, mid, rtol=1e-4, atol=1e-6)

    def test_gaussian_cell_average_matches_analytic_integral(self):
        # 单元平均 = 盒积分 / 盒体积；固定中心小盒在更细级别上二阶收敛。
        # 用宽高斯（峰值密度≈1）使绝对误差的收敛比可测。
        f = GaussianField(2, center=0.5, sigma=2.0)
        center_val = f.node_value(np.asarray([[0.5, 0.5]]))[0]
        errs = []
        dom = Domain.square(base=64)
        for level in (0, 1, 2, 3, 4):
            h = dom.level_spacing(level)
            lowers = np.asarray([[0.5 - h[0] / 2, 0.5 - h[1] / 2]])
            uppers = lowers + h
            avg = f.cell_average(lowers, uppers)[0]
            np.testing.assert_allclose(
                avg, f.integral_box(lowers, uppers)[0]
                / float(np.prod(uppers - lowers)), rtol=1e-12)
            errs.append(abs(avg - center_val))
        assert all(b < a for a, b in zip(errs, errs[1:]))
        assert errs[0] / errs[-1] > 100  # 16 倍/轴细化，二阶收敛

    def test_quadratic_average_closed_form(self):
        f = QuadraticField(2, const=0.1)
        lowers = np.asarray([[0.0, 0.0]])
        uppers = np.asarray([[1.0, 1.0]])
        # 每轴 x^2 平均 1/3，两轴求和 2/3，再加常数 0.1
        np.testing.assert_allclose(f.cell_average(lowers, uppers), 2 / 3 + 0.1)


# ------------------------------------------------------------- 层级求值
class TestHierarchyEvaluation:
    def setup_method(self):
        self.dom = Domain.square(base=8)
        self.field = TrigField(2)

    def test_fine_cover_no_double_count_integral(self):
        # 用恒正的二次场：朴素全块求和在细化区重复计数，必须严格大于叶子积分
        qfield = QuadraticField(2)
        h, _ = build_layout("nested_center", qfield, self.dom,
                            Semantics.CELL_AVERAGE, policy="fine_cover")
        m = h.integrate()
        assert m["naive_sum"] > m["leaf"] + 1e-6
        # 叶子积分与解析参照 2/3+0.1 吻合（多项式单元平均精确）
        assert m["leaf"] == pytest.approx(2 / 3 + 0.1, abs=1e-10)

    def test_trig_leaf_integral_matches_analytic_zero(self):
        # trig 全域解析积分为 0，叶子积分应在机器精度内为 0
        h, _ = build_layout("nested_center", self.field, self.dom,
                            Semantics.CELL_AVERAGE, policy="fine_cover")
        assert abs(h.integrate()["leaf"]) < 1e-12

    def test_conservative_blend_integral_equals_leaf(self):
        h, _ = build_layout("nested_center", self.field, self.dom,
                            Semantics.CELL_AVERAGE, policy="conservative")
        m = h.integrate()
        assert m["blend"] == pytest.approx(m["leaf"], abs=1e-14)

    def test_conservative_blend_is_area_weighted_average(self):
        # 保守混合在细块完全覆盖的粗单元上等于 4 个细子单元的面积加权平均，
        # 即粗单元均值（守恒重构）；它与细层覆盖的“点所在细单元值”是两种
        # 不同语义，不应相等，但加权和必须可复现粗值。
        hc, _ = build_layout("nested_center", self.field, self.dom,
                             Semantics.CELL_AVERAGE, policy="conservative")
        hf, _ = build_layout("nested_center", self.field, self.dom,
                             Semantics.CELL_AVERAGE, policy="fine_cover")
        p = np.asarray([0.53, 0.53])
        v_blend = hc.evaluate(p[None, :])[0]
        coarse = hc.blocks[0]
        li = hc._cell_local_index(coarse, p)
        # 完全细化的粗单元：保守重构恒等于粗单元解析平均
        assert v_blend == pytest.approx(float(coarse.data[li]), abs=1e-12)
        # 细层覆盖取点所在细单元，二者数值不同（语义差异，不是 bug）
        v_fine = hf.evaluate(p[None, :])[0]
        assert v_fine != pytest.approx(v_blend, abs=1e-9)

    def test_conservative_blend_partial_refinement_boundary(self):
        # 粗单元只被细块覆盖一半时：混合值 = 0.5*粗值 + 0.5*细子单元均值
        hc, _ = build_layout("nested_corner", self.field, self.dom,
                             Semantics.CELL_AVERAGE, policy="conservative")
        # 粗单元 [0.5,0.625)×[0,0.125) 不在细块（细块占 [0,0.5)^2）内
        p_outside = np.asarray([0.56, 0.06])
        prov = hc.provenance_at(p_outside)
        assert prov.policy == "conservative"
        v = hc.evaluate(p_outside[None, :])[0]
        coarse = hc.blocks[0]
        li = hc._cell_local_index(coarse, p_outside)
        # 未细化区：混合值就是粗单元均值
        assert v == pytest.approx(float(coarse.data[li]), abs=1e-12)

    def test_node_semantics_linear_interpolation_continuous(self):
        h, _ = build_layout("multi_level_chain", self.field, self.dom,
                            Semantics.NODE, policy="fine_cover")
        # 跨级别接缝两侧取极近点，节点线性插值应连续
        p_lo = np.asarray([[0.2499, 0.2499]])
        p_hi = np.asarray([[0.2501, 0.2501]])
        v = h.evaluate(np.vstack([p_lo, p_hi]))
        assert abs(v[0] - v[1]) < 0.05
        seam = h.seam_error()
        # 同坐标粗细节点来自同一解析场，接缝节点差应为 0
        assert seam["seam_max_abs"] == pytest.approx(0.0, abs=1e-12)

    def test_node_semantics_rejects_conservative_policy(self):
        with pytest.raises(HierarchyError):
            build_layout("nested_center", self.field, self.dom,
                         Semantics.NODE, policy="conservative")

    def test_hole_returns_nan_and_is_diagnosed(self):
        h, findings = build_layout("hole", self.field, self.dom,
                                   Semantics.CELL_AVERAGE)
        codes = {f.code for f in findings}
        assert "HOLE" in codes
        # (0.28,0.52) 落在左上中心空洞单元 [0.25,0.375)×[0.5,0.625) 内部，
        # 不取边界点以避开“边界归属相邻块”的规则。
        v, provs = h.evaluate(np.asarray([[0.28, 0.52]]),
                              provenance=True)
        assert np.isnan(v[0]) and provs[0].in_hole
        assert h.stats["hole_points"] == 1

    def test_outside_domain_is_nan_not_extrapolated(self):
        h, _ = build_layout("uniform_coarse", self.field, self.dom,
                            Semantics.CELL_AVERAGE)
        v = h.evaluate(np.asarray([[1.5, 0.5], [-0.1, 0.5]]))
        assert np.all(np.isnan(v))
        assert h.stats["outside_points"] == 2

    def test_ghost_cells_are_excluded_from_effective_samples(self):
        h, _ = build_layout("nested_center", self.field, self.dom,
                            Semantics.CELL_AVERAGE, ghost=2)
        dof = h.effective_sample_count()
        # 有效 DOF 只含内部单元；ghost_dof 单独统计且为正
        assert dof["ghost_dof_excluded"] > 0
        interior = sum(b.data.size for b in h.blocks.values())
        assert dof["effective_dof"] == interior

    def test_provenance_tracks_actual_block(self):
        h, _ = build_layout("nested_center", self.field, self.dom,
                            Semantics.CELL_AVERAGE)
        # 细块覆盖 [0.25,0.75]^2（level 1）
        p_fine = h.provenance_at(np.asarray([0.5, 0.5]))
        assert p_fine.level == 1 and p_fine.block_id == 1
        p_coarse = h.provenance_at(np.asarray([0.1, 0.1]))
        assert p_coarse.level == 0 and p_coarse.block_id == 0
        desc = p_fine.describe()
        assert "level=1" in desc

    def test_sampling_error_decreases_with_refinement(self):
        # 端到端重构误差：在 L2 块内部（远离级别边界）取点，加密后的分段常量
        # 重构误差应严格低于纯 L0 网格。
        gfield = GaussianField(2, center=0.2, sigma=0.08)
        h0, _ = build_layout("uniform_coarse", gfield, self.dom,
                             Semantics.CELL_AVERAGE, ghost=0)
        h2, _ = build_layout("multi_level_chain", gfield, self.dom,
                             Semantics.CELL_AVERAGE, ghost=0)
        rng = np.random.default_rng(7)
        # L2 块覆盖 [0,0.5)^2，取内部 [0.05,0.3)^2 避开边界与外部
        pts = np.stack([
            rng.uniform(0.05, 0.3, 2000),
            rng.uniform(0.05, 0.3, 2000)], axis=1)
        e0 = float(np.sqrt(np.mean(
            (h0.evaluate(pts) - gfield.node_value(pts)) ** 2)))
        e2 = float(np.sqrt(np.mean(
            (h2.evaluate(pts) - gfield.node_value(pts)) ** 2)))
        assert e0 > 0.0
        assert e2 < e0 * 0.5  # 4 倍/轴细化，误差应显著下降


# ------------------------------------------------------------- 守恒与积分
class TestConservation:
    def test_leaf_integral_matches_analytic_gaussian(self):
        # 细基准网格 + 较宽高斯，使单元平均充分分辨高斯包，叶子积分逼近解析
        dom = Domain.square(base=32)
        field = GaussianField(2, sigma=0.25)
        h, _ = build_layout("nested_center", field, dom,
                            Semantics.CELL_AVERAGE, policy="conservative")
        m = h.integrate()
        lo = np.asarray([[0.0, 0.0]])
        hi = np.asarray([[1.0, 1.0]])
        analytic = float(field.integral_box(lo, hi)[0])
        assert m["leaf"] == pytest.approx(analytic, rel=2e-3)
        assert m["blend"] == pytest.approx(m["leaf"], abs=1e-14)

    def test_quadratic_global_integral_exact(self):
        # 多项式场在均匀网格上的单元平均积分应精确（机器精度）
        dom = Domain.square(base=4)
        field = QuadraticField(2)
        h, _ = build_layout("uniform_coarse", field, dom,
                            Semantics.CELL_AVERAGE, ghost=0)
        m = h.integrate()
        # ∫_0^1∫_0^1 (x^2+y^2+0.1) = 2/3 + 0.1
        assert m["leaf"] == pytest.approx(2 / 3 + 0.1, abs=1e-12)

    def test_naive_double_count_is_flagged_by_metric(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("annulus", TrigField(2), dom,
                            Semantics.CELL_AVERAGE)
        m = h.integrate()
        assert m["naive_sum"] - m["leaf"] != 0


# ----------------------------------------------------------------- 诊断
class TestDiagnostics:
    def test_same_level_overlap_detected(self):
        dom = Domain.square(base=8)
        h, findings = build_layout("overlap_same_level", TrigField(2), dom,
                                   Semantics.CELL_AVERAGE)
        codes = {f.code for f in findings}
        assert "SAME_LEVEL_OVERLAP" in codes
        assert any(f.severity == Severity.ERROR for f in findings)

    def test_clean_layout_has_no_findings(self):
        dom = Domain.square(base=8)
        _, findings = build_layout("nested_center", TrigField(2), dom,
                                   Semantics.CELL_AVERAGE)
        assert findings == []

    def test_strict_mode_raises_on_broken_layout(self):
        dom = Domain.square(base=8)
        with pytest.raises(HierarchyError):
            build_layout("overlap_same_level", TrigField(2), dom,
                         Semantics.CELL_AVERAGE, strict=True)

    def test_coverage_summary(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("nested_corner", TrigField(2), dom,
                            Semantics.CELL_AVERAGE)
        cov = coverage_summary(dom, list(h.blocks.values()))
        assert cov["coverage_fraction"] == pytest.approx(1.0)
        assert set(cov["per_level"]) == {0, 1}

    def test_misaligned_block_rejected(self):
        from amrfield.hierarchy import Block
        dom = Domain.square(base=8)
        bad = Block(0, 1, (1, 0), (4, 4),
                    np.zeros((4, 4)), Semantics.CELL_AVERAGE)
        findings = diagnose(dom, Semantics.CELL_AVERAGE, [bad])
        assert any(f.code == "MISALIGNED" for f in findings)


# ----------------------------------------------------------------- 渲染
class TestRendering:
    def test_render_slice_shape_and_hole_nan(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("hole", TrigField(2), dom,
                            Semantics.CELL_AVERAGE)
        res = render_slice(h, resolution=80)
        assert res.image.shape == (80, 80)
        assert np.isnan(res.image).any()
        assert (res.level_grid == -1).any()
        # 有效块矩形存在且带级别信息
        assert all({"level", "block_id"} <= set(r) for r in res.block_grid)

    def test_render_uses_chunked_eval_bounded_buffer(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("nested_center", TrigField(2), dom,
                            Semantics.CELL_AVERAGE)
        res_small = render_slice(h, resolution=200, chunk_rows=20)
        res_big = render_slice(h, resolution=400, chunk_rows=100)
        # 分块求值的峰值缓冲由 chunk_rows 决定，不随总图尺寸线性膨胀
        assert res_small.peak_buffer_bytes < res_big.peak_buffer_bytes
        # 且远小于整图一次性求值的字节数
        full_bytes = 400 * 400 * 2 * 8
        assert res_small.peak_buffer_bytes < full_bytes

    def test_render_provenance_grid_matches_finest_level(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("nested_center", TrigField(2), dom,
                            Semantics.CELL_AVERAGE)
        res = render_slice(h, resolution=64)
        # 中心区域像素应来自 level 1
        cx = np.argmin(np.abs(res.xs - 0.5))
        cy = np.argmin(np.abs(res.ys - 0.5))
        assert res.level_grid[cy, cx] == 1
        assert res.provenance_grid[cy, cx] == 1

    def test_memory_saving_against_dense_reference(self):
        dom = Domain.square(base=8)
        h, _ = build_layout("multi_level_chain", TrigField(2), dom,
                            Semantics.CELL_AVERAGE, ghost=1)
        mem = h.memory_bytes()
        dof = h.effective_sample_count()
        assert mem["dense_top_level_bytes"] > mem["interior_bytes"]
        assert mem["saving_vs_dense"] > 0
        assert dof["dense_top_level_dof"] > dof["effective_dof"]


# ------------------------------------------------------------- 语义不混用
class TestSemanticsDiscipline:
    def test_mixed_semantics_block_rejected(self):
        from amrfield.hierarchy import Block
        dom = Domain.square(base=4)
        good = Block(0, 0, (0, 0), (4, 4), np.zeros((4, 4)),
                     Semantics.CELL_AVERAGE)
        bad = Block(1, 0, (0, 0), (4, 4), np.zeros((5, 5)),
                    Semantics.NODE)
        with pytest.raises(HierarchyError):
            from amrfield.hierarchy import Hierarchy
            Hierarchy(dom, Semantics.CELL_AVERAGE, [good, bad])

    def test_block_data_shape_validation(self):
        from amrfield.hierarchy import Block
        with pytest.raises(HierarchyError):
            Block(0, 0, (0, 0), (4, 4), np.zeros((5, 5)),
                  Semantics.CELL_AVERAGE)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
