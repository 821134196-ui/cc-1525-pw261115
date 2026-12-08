"""合成流量 × 已知真实分布的验证测试。

三类证据形态（fine 细直方图 / coarse 粗桶 / sketch 近似锚点）都要能把
采集器合并出的分位与 ``LognormalMixture`` 的解析真值（erf CDF + 对数二分
求逆）对照；并跑一个小规模三策略实验，锁定权衡结论的方向。
"""

import math
import unittest

from release_gate.collector import Collector
from release_gate.dist import CANON_EDGES, Histogram, pooled_truth
from release_gate.experiment import run_experiment, run_one
from release_gate.gate import GatePolicy
from release_gate.sim import (
    Simulation,
    make_fleet,
    normal_latency,
    peaky_latency,
)


def _run_kind_fleet(kind: str, ticks: int = 3, seed: int = 7):
    """跑一个 6 实例舰队（4 普通 + 2 高峰），返回 (collector, sim, truth_segments)。"""
    specs = make_fleet(n=6, peaky_ids=("i2", "i5"), kind=kind, seed=seed)
    # make_fleet 的高峰 id 默认为 i2/i7；n=6 时把第二个高峰改到 i5
    for s in specs:
        if s.id in ("i2", "i5"):
            s.rate = 6400.0
            s.base = peaky_latency()
        else:
            s.rate = 4000.0
            s.base = normal_latency()
    sim = Simulation(specs)
    col = Collector()
    segments = []
    for t in range(ticks):
        res = sim.step(t)
        col.ingest_many(res.reports)
        segments.extend(res.truth_segments)
    return col, sim, segments


def _pooled_truth_from_segments(segments):
    """按每个 tick×实例的实际采样权重汇总成池化真值混合。"""
    grouped: dict[str, tuple[float, object]] = {}
    for seg in segments:
        key = seg.instance_id
        if key not in grouped:
            grouped[key] = (0.0, seg.mixture)
        w, mix = grouped[key]
        grouped[key] = (w + seg.weight, mix)
    return pooled_truth([(w, mix) for w, mix in grouped.values()])


class TestTruthRecoveryByReportKind(unittest.TestCase):
    def test_fine_histogram_matches_ground_truth(self):
        col, _, segments = _run_kind_fleet("fine")
        truth = _pooled_truth_from_segments(segments)
        cohort = col.build_cohort("v1.0.0", tick_lo=0, tick_hi=2)
        self.assertIsNotNone(cohort)
        for q, tol in ((0.50, 0.05), (0.95, 0.06), (0.99, 0.08)):
            est = cohort.quantiles[q].value
            tq = truth.quantile(q)
            rel = abs(est - tq) / tq
            self.assertLess(rel, tol, f"fine q={q}: est={est:.1f} truth={tq:.1f} rel={rel:.3f}")
        # 高样本量下保守区间应覆盖真值（p99）
        qp = cohort.quantiles[0.99]
        self.assertLessEqual(qp.lo(), truth.quantile(0.99) * 1.02)
        self.assertGreaterEqual(qp.hi(), truth.quantile(0.99) * 0.98)

    def test_coarse_histogram_localizes_but_carries_wide_uncertainty(self):
        col, _, segments = _run_kind_fleet("coarse")
        truth = _pooled_truth_from_segments(segments)
        cohort = col.build_cohort("v1.0.0", tick_lo=0, tick_hi=2)
        q99 = cohort.quantiles[0.99]
        t99 = truth.quantile(0.99)

        # 原始粗网格合并直方图：q99 的硬桶必须仍包含真值所在区间
        raw = None
        for r in col.reports:
            h = Histogram(edges=r.edges, counts=[float(c) for c in r.counts],
                          below=r.below, above=r.above)
            raw = h if raw is None else raw.add_same_grid(h)
        raw_q99 = raw.quantile(0.99)
        self.assertLessEqual(raw_q99.lo_bucket, t99)
        self.assertGreaterEqual(raw_q99.hi_bucket, t99)
        # 重分箱后的模型点估计允许偏差（桶内对数均匀假设），但不得逃出
        # 该分位对应的原始粗桶硬边界——粗分布仍把答案定位在正确的 4× 区间内。
        self.assertGreaterEqual(q99.value, raw_q99.lo_bucket * 0.99)
        self.assertLessEqual(q99.value, raw_q99.hi_bucket * 1.01)

        # 关键纪律：粗网格几何不确定度下限（0.5*ln(4)≈0.693）必须传播到
        # 合并分位，使区间显著变宽，粗证据不能对小差异产出 PASS/BLOCK。
        self.assertGreaterEqual(q99.r_log, 0.60)
        width_log = math.log(q99.hi() / q99.lo())
        self.assertGreater(width_log, 1.3)  # 区间跨度 > e^1.3 ≈ 3.7×

        # 门禁级后果：粗队列与自身比较（比值恒为 1）仍只能得到 HOLD
        # （灰色区间），而不是 PASS——更多采样只缩小抽样 SE，消不掉分辨率 r。
        res = GatePolicy().evaluate(cohort, cohort)
        self.assertEqual(res.decision, "HOLD")
        self.assertTrue(any(f.code.endswith("_GRAY") for f in res.hold_findings))

    def test_sketch_anchors_recover_distribution_within_eps(self):
        col, _, segments = _run_kind_fleet("sketch")
        truth = _pooled_truth_from_segments(segments)
        cohort = col.build_cohort("v1.0.0", tick_lo=0, tick_hi=2)
        self.assertEqual(cohort.quality, "approx_only")
        for q, tol in ((0.50, 0.10), (0.95, 0.12), (0.99, 0.15)):
            est = cohort.quantiles[q].value
            tq = truth.quantile(q)
            rel = abs(est - tq) / tq
            self.assertLess(rel, tol, f"sketch q={q}: est={est:.1f} truth={tq:.1f} rel={rel:.3f}")
        # 草图误差界必须传播进 r_log（不得把近似伪装成精确）
        self.assertGreaterEqual(cohort.quantiles[0.99].r_log, 0.025)


class TestScenarioMatrixSeed0(unittest.TestCase):
    """种子 0 下三策略在 9 个场景的关键方向（完整聚合见 cli validate）。"""

    def test_tiered_handles_all_nine_scenarios(self):
        expected = {
            "healthy_fine": "correct_release",
            "restart_churn": "correct_release",
            "missing_reports": "correct_release",
            "sketch_healthy": "correct_release",
            "coarse_healthy": "evidence_escalation",
            "fast_regression": "correct_pause_regression",
            "rare_peak_storm": "correct_pause_regression",
            "transient_blip": "acute_event_contained",
            "error_storm": "correct_pause_regression",
        }
        for sc, want in expected.items():
            rec = run_one("tiered", sc, 0)
            self.assertEqual(rec.outcome, want,
                             msg=f"{sc}: got {rec.outcome} action={rec.action_tick} "
                                 f"reason={rec.pause_reason}")

    def test_extend_first_misses_one_tick_blip(self):
        rec = run_one("extend_first", "transient_blip", 0)
        self.assertEqual(rec.outcome, "missed_acute_event")
        self.assertIsNotNone(rec.release_tick)
        self.assertGreaterEqual(rec.release_tick, 8)

    def test_pause_now_false_pauses_healthy_restart_windows(self):
        for sc in ("healthy_fine", "restart_churn", "missing_reports",
                   "sketch_healthy", "coarse_healthy"):
            rec = run_one("pause_now", sc, 0)
            self.assertEqual(rec.outcome, "false_pause_benign", msg=sc)
            self.assertEqual(rec.action_tick, 3, msg=sc)
            self.assertIn("SHORT_WINDOW", rec.pause_reason or "", msg=sc)


class TestSmallExperimentSweep(unittest.TestCase):
    def test_two_seed_sweep_invariants(self):
        report = run_experiment(seeds=2)
        table = report["table"]
        # 分层策略：2 个种子 × 9 场景全部正确处置
        for sc in report["scenarios"]:
            cell = table[sc]["tiered"]
            self.assertEqual(cell["correct_rate"], 1.0, msg=f"tiered {sc}: {cell['outcomes']}")
        # 立即暂停派：所有健康场景 100% 误暂停
        for sc in ("healthy_fine", "restart_churn", "missing_reports",
                   "sketch_healthy", "coarse_healthy"):
            cell = table[sc]["pause_now"]
            self.assertEqual(cell["false_pause_rate"], 1.0, msg=f"pause_now {sc}")
        # 先延长派：瞬态尖峰在两个种子上都被错过（事件滚出滚动窗口后放行）
        ext_blip = table["transient_blip"]["extend_first"]
        self.assertEqual(ext_blip["outcomes"].get("missed_acute_event"), 2)
        # 急性回归：分层绊线暴露的 V2 伤害显著低于强制等待的延长派
        for sc in ("fast_regression", "error_storm"):
            t_harm = table[sc]["tiered"]["mean_harm_exposed_v2"]
            e_harm = table[sc]["extend_first"]["mean_harm_exposed_v2"]
            self.assertLess(t_harm, e_harm * 0.5,
                            msg=f"{sc}: tiered harm={t_harm} extend={e_harm}")


if __name__ == "__main__":
    unittest.main()
