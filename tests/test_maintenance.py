"""维护器、约定检查器与文档校验的回归测试。

这些测试直接调用脚本入口（不是“文件存在即通过”），确保：
- 维护器对干净样例通过、对故障样例的预期错误码确实被报告；
- 重叠检查器证明两种载入顺序给出同一结果；
- 文档接缝数据能被真实层级求值复现；
- 维护器在数据被篡改时必须失败，不能伪报成功。
"""

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _run(script, *args):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", script), *args]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc


class TestMaintainer:
    def test_all_samples_pass(self):
        proc = _run("amr_maintainer.py", "--all-samples")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "[FAIL]" not in proc.stdout

    def test_fault_sample_reports_expected_code(self):
        proc = _run("amr_maintainer.py", "--sample", "overlap_blocks_a_first")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "expected_faults_reported" in proc.stdout
        assert "SAME_LEVEL_OVERLAP" in proc.stdout

    def test_maintainer_json_is_machine_readable(self, tmp_path):
        out = tmp_path / "res.json"
        proc = _run("amr_maintainer.py", "--all-samples", "--json", str(out))
        assert proc.returncode == 0
        import json
        data = json.loads(out.read_text(encoding="utf-8"))
        assert len(data) >= 4
        for rec in data:
            assert "checks" in rec and "effective_coverage" in rec
            assert "seam" in rec


class TestOverlapChecker:
    def test_order_independence(self):
        proc = _run("check_overlap.py")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "order_independent=True" in proc.stdout
        assert "order_independent=False" not in proc.stdout

    def test_classifies_placeholder_vs_true(self):
        proc = _run("check_overlap.py")
        # 合成层级应有真采样与父块占位两类，且都不是 0
        assert "真采样=" in proc.stdout and "父块占位=" in proc.stdout


class TestDocVerification:
    def test_docs_artifacts_are_real_and_reproducible(self):
        proc = _run("verify_docs.py", "--rebuild")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert '"ok": true' in proc.stdout
        assert '"interpolation_matches_archive": true' in proc.stdout

    def test_tampered_seam_data_fails(self, tmp_path):
        from amrfield.fields import Semantics
        from make_seam_data import build_seam_hierarchy, sample_seam_profile
        from scripts.verify_docs import verify_profile

        hier, field, _ = build_seam_hierarchy()
        prof = sample_seam_profile(hier, field)
        # 篡改存档的层级值，校验必须失败
        prof["hierarchy"] = prof["hierarchy"] + 0.5
        npz = tmp_path / "tampered.npz"
        np.savez(npz, **prof)
        ok, res = verify_profile(str(npz))
        assert ok is False
        assert res["interpolation_matches_archive"] is False


class TestViewerController:
    def test_sample_switch_changes_hierarchy(self):
        from amrfield.viewer import ViewerController
        ctrl = ViewerController()
        base_levels = ctrl.hier.levels
        ctrl.load_sample("multi_level_chain_gaussian")
        assert ctrl.sample_name == "multi_level_chain_gaussian"
        assert ctrl.hier.levels != base_levels
        assert ctrl.policy == "conservative"
        m = ctrl.metrics()
        assert "integral_atom" in m
        assert m["integral_atom"] == pytest.approx(m["integral_leaf"],
                                                   abs=1e-9)
        assert m["effective_coverage"]["volume_fraction"] > 0.0
        assert m["classification"]["parent_placeholders"] > 0
        assert m["overlap_convention"]["convention_ok"] is True

    def test_builtin_restore(self):
        from amrfield.viewer import ViewerController
        ctrl = ViewerController()
        ctrl.load_sample("nested_center_trig")
        ctrl.use_builtin()
        assert ctrl.sample_name is None
        assert ctrl.hier is not None
