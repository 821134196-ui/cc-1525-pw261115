"""采集器与门禁集成测试：版本分队列、缺失≠零、短窗成熟、三态决策、包络。

这些测试既用手工构造的报告（精确控制覆盖量），也用 ``sim`` 的合成流量
端到端驱动（已知真值场景 + 三种策略）。
"""

import random
import unittest

from release_gate.collector import Collector, ExpectedCohort
from release_gate.experiment import (
    build_specs,
    expected_volume,
    run_one,
)
from release_gate.gate import GatePolicy
from release_gate.reports import DistributionReport
from release_gate.dist import CANON_EDGES
from release_gate.sim import (
    V1, V2,
    Simulation,
    bin_samples,
    make_fleet,
    normal_latency,
)


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def fine_report(iid, version, tick, n, *, window_sec=60.0, seed=0,
                mix=None, errors=0):
    """用已知分布采样 n 个样本并打成规范细网格报告。"""
    rng = random.Random(seed * 100003 + sum(ord(c) for c in iid) * 1009 + tick * 7919)
    mix = mix or normal_latency()
    samples = [mix.sample(rng) for _ in range(n)]
    counts, below, above = bin_samples(samples, CANON_EDGES)
    w_start = tick * 60.0
    return DistributionReport(
        instance_id=iid, version=version, tick=tick,
        window_start=w_start, window_end=w_start + window_sec,
        window_sec=window_sec, kind="histogram",
        edges=CANON_EDGES, counts=counts, below=below, above=above,
        approx_eps=0.0, errors=errors, total_requests=n,
        note="test-fine",
    )


def build_sim(specs):
    return Simulation(specs)


class TestVersionSeparation(unittest.TestCase):
    def test_same_instance_versions_never_pooled(self):
        """切换期同一实例的 V1/V2 报告必须分队列；合并只在版本队列内发生。"""
        specs = make_fleet(n=4, peaky_ids=(), kind="fine", seed=11)
        sim = build_sim(specs)
        col = Collector()

        for t in range(2):  # t0,t1：全舰队 V1
            col.ingest_many(sim.step(t).reports)

        sim.set_version("i0", V2, restart_tick=2)  # i0 在 t2 重启切 V2
        for t in range(2, 5):
            col.ingest_many(sim.step(t).reports)

        self.assertEqual(col.versions(), [V1, V2])

        v1 = col.build_cohort(V1, tick_lo=0, tick_hi=4)
        v2 = col.build_cohort(V2, tick_lo=0, tick_hi=4)
        self.assertIsNotNone(v1)
        self.assertIsNotNone(v2)

        v1_ev = {e.instance_id: e for e in v1.instances}
        v2_ev = {e.instance_id: e for e in v2.instances}
        # i0 在两个版本队列里都有证据，但 tick 集合不重叠
        self.assertEqual(v1_ev["i0"].ticks, [0, 1])
        self.assertEqual(v2_ev["i0"].ticks, [2, 3, 4])
        # 其余 3 个实例全程 V1
        self.assertEqual(set(v1_ev), {"i0", "i1", "i2", "i3"})
        self.assertEqual(set(v2_ev), {"i0"})
        # 样本量严格按版本归属：V2 队列只含 i0 的 3 条报告
        v2_reports = col.reports_of(V2)
        self.assertEqual(len(v2_reports), 3)
        self.assertAlmostEqual(
            v2.total_samples,
            sum(r.total_requests for r in v2_reports),
            delta=1.0,
        )
        # V1 队列合并计数 ≠ 把 i0 的 V2 报告也算进去
        v1_reports = col.reports_of(V1)
        self.assertAlmostEqual(
            v1.total_samples,
            sum(r.total_requests for r in v1_reports),
            delta=1.0,
        )


class TestMissingIsCoverageGap(unittest.TestCase):
    def test_no_candidate_data_is_hold_not_zero(self):
        res = GatePolicy().evaluate(None, None)
        self.assertEqual(res.decision, "HOLD")
        self.assertIn("NO_CANDIDATE_DATA", {f.code for f in res.findings})

    def test_missing_instance_becomes_coverage_hold(self):
        """计划 3 个候选实例但只有 2 个上报 → 实例覆盖缺口 HOLD，
        缺失实例绝不出现在合并计数里、也不补 0。"""
        col = Collector()
        for iid in ("i0", "i1"):
            for t in (0, 1):
                col.ingest(fine_report(iid, V2, t, 12_000, seed=5))
        cand = col.build_cohort(
            V2, tick_lo=0, tick_hi=1,
            expected=ExpectedCohort(V2, instances=3, expected_requests=72_000.0),
        )
        self.assertEqual(cand.usable_instances, 2)
        self.assertAlmostEqual(cand.instance_coverage, 2 / 3, delta=1e-6)
        # 合并总量恰好是两条实例之和（没有第三个实例的 0 计数混入）
        self.assertAlmostEqual(cand.total_samples, 48_000, delta=1.0)

        res = GatePolicy().evaluate(cand, None)
        codes = {f.code for f in res.findings}
        self.assertEqual(res.decision, "HOLD")
        self.assertIn("COVERAGE_INSTANCES", codes)
        self.assertIn("COVERAGE_TRAFFIC", codes)
        # 采集器只按实际上报分组：缺失的 i2 不出现在 instances 中，
        # 覆盖缺口由 expected.instances=3 与 usable=2 的差值暴露。
        self.assertEqual({e.instance_id for e in cand.instances}, {"i0", "i1"})


    def test_missing_error_metric_is_not_zero(self):
        col = Collector()
        for iid in ("i0", "i1"):
            for t in (0, 1):
                r = fine_report(iid, V2, t, 12_000, seed=9, errors=None)
                col.ingest(r)
        cand = col.build_cohort(
            V2, tick_lo=0, tick_hi=1,
            expected=ExpectedCohort(V2, instances=2, expected_requests=48_000.0),
        )
        self.assertIsNone(cand.error_count)  # 缺失，而不是 0
        self.assertFalse(cand.error_metric_complete)
        res = GatePolicy().evaluate(cand, cand)  # 基线同构（仅用于越过基线分支）
        codes = {f.code for f in res.findings}
        self.assertEqual(res.decision, "HOLD")
        self.assertIn("ERROR_METRIC_MISSING", codes)


class TestWindowMaturity(unittest.TestCase):
    def test_restart_short_window_excluded_then_matures(self):
        """重启 tick 的 20s 短窗单独看不成熟（排除出合并）；
        累计到 ≥120s 且样本达标后纳入，健康分布可 PASS。"""
        specs = make_fleet(n=4, peaky_ids=(), kind="fine",
                           rates={"i0": 8000.0}, seed=21)
        sim = Simulation(specs)
        col = Collector()
        sim.set_version("i0", V2, restart_tick=1)  # i0 在 t1 重启（20s 窗）
        for t in range(4):
            col.ingest_many(sim.step(t).reports)

        # 窗口 t0..t1：i0 累计 60+20=80s < 120 → 不可用
        early = col.build_cohort(
            V2, tick_lo=0, tick_hi=1,
            expected=ExpectedCohort(V2, 1, expected_volume(sim, ["i0"], 0, 1)),
        )
        self.assertEqual(early.usable_instances, 0)
        self.assertTrue(any("window_sec" in r for r in early.instances[0].exclude_reasons))
        res_early = GatePolicy().evaluate(early, None)
        self.assertEqual(res_early.decision, "HOLD")
        self.assertIn("INSTANCE_EVIDENCE_IMMATURE", {f.code for f in res_early.findings})

        # 窗口 t0..t3：60+20+60+60=200s → 成熟
        mature = col.build_cohort(
            V2, tick_lo=0, tick_hi=3,
            expected=ExpectedCohort(V2, 1, expected_volume(sim, ["i0"], 0, 3)),
        )
        self.assertEqual(mature.usable_instances, 1)
        self.assertGreaterEqual(mature.instances[0].window_sec, 120.0)
        self.assertGreaterEqual(mature.total_samples, 15_000)


class TestGateDecisionsHandCrafted(unittest.TestCase):
    def _healthy_switchover_collector(self):
        """V1 三实例 t0..2 健康；V2 同样三实例 t3..5（t3 为重启短窗）。"""
        col = Collector()
        for iid in ("i0", "i1", "i2"):
            for t in (0, 1, 2):
                col.ingest(fine_report(iid, V1, t, 8_000, seed=100 + t, errors=8))
            for t in (3, 4, 5):
                n = 2_700 if t == 3 else 8_000
                win = 20.0 if t == 3 else 60.0
                col.ingest(fine_report(iid, V2, t, n, window_sec=win,
                                       seed=200 + t, errors=2 if t == 3 else 8))
        return col

    def test_healthy_switchover_passes(self):
        col = self._healthy_switchover_collector()
        base = col.build_cohort(
            V1, tick_lo=0, tick_hi=2,
            expected=ExpectedCohort(V1, 3, 72_000.0),
        )
        cand = col.build_cohort(
            V2, tick_lo=3, tick_hi=5,
            expected=ExpectedCohort(V2, 3, 3 * (2_700 + 8_000 + 8_000)),
        )
        res = GatePolicy().evaluate(cand, base)
        self.assertEqual(res.decision, "PASS",
                         msg="\n".join(f"{f.severity} {f.code}: {f.message}"
                                      for f in res.findings))
        for q, qr in res.comparison["quantiles"].items():
            self.assertAlmostEqual(qr["ratio"], 1.0, delta=0.25, msg=f"q={q}")

    def test_pinned_baseline_deepcopy_survives(self):
        col = self._healthy_switchover_collector()
        base = col.build_cohort(V1, tick_lo=0, tick_hi=2)
        pinned = col.pin_baseline(base)
        self.assertIsNot(pinned, base)
        before = pinned.total_samples
        # 继续摄入新报告并重建实时 V1 队列（切换后旧窗口不再增长）
        for t in (6, 7):
            col.ingest(fine_report("i9", V1, t, 9_000, seed=999 + t))
        self.assertEqual(col.get_pinned_baseline().total_samples, before)
        # 钉存快照仍可作为基线完成比较
        cand = col.build_cohort(
            V2, tick_lo=3, tick_hi=5,
            expected=ExpectedCohort(V2, 3, 3 * 18_700),
        )
        res = GatePolicy().evaluate(cand, col.get_pinned_baseline())
        self.assertIn(res.decision, ("PASS", "HOLD"))  # 手工数据抽样下不应 BLOCK
        self.assertFalse(res.block_findings)


class TestEndToEndScenarioGate(unittest.TestCase):
    """用 experiment 的完整 tick 驱动验证关键场景的门禁结局（种子 0 确定性）。"""

    def test_healthy_fine_releases(self):
        rec = run_one("tiered", "healthy_fine", 0)
        self.assertEqual(rec.outcome, "correct_release")
        self.assertIsNotNone(rec.release_tick)
        self.assertLessEqual(rec.release_tick, 12)

    def test_restart_churn_releases(self):
        rec = run_one("tiered", "restart_churn", 0)
        self.assertEqual(rec.outcome, "correct_release")

    def test_missing_reports_releases_after_maturation(self):
        rec = run_one("tiered", "missing_reports", 0)
        self.assertEqual(rec.outcome, "correct_release")
        self.assertLessEqual(rec.release_tick, 12)

    def test_sketch_healthy_releases(self):
        rec = run_one("tiered", "sketch_healthy", 0)
        self.assertEqual(rec.outcome, "correct_release",
                         msg=f"action={rec.action_tick} reason={rec.pause_reason}")

    def test_coarse_healthy_escalates_not_releases(self):
        rec = run_one("tiered", "coarse_healthy", 0)
        self.assertEqual(rec.outcome, "evidence_escalation")
        self.assertEqual(rec.action_tick, 7)
        self.assertIn("HOLD_CAP", rec.pause_reason or "")

    def test_fast_regression_tripwire_pauses_t0(self):
        rec = run_one("tiered", "fast_regression", 0)
        self.assertEqual(rec.outcome, "correct_pause_regression")
        self.assertEqual(rec.action_tick, 0)
        self.assertIn("TRIPWIRE", rec.pause_reason or "")

    def test_error_storm_tripwire_pauses_t0(self):
        rec = run_one("tiered", "error_storm", 0)
        self.assertEqual(rec.outcome, "correct_pause_regression")
        self.assertEqual(rec.action_tick, 0)
        self.assertIn("TRIPWIRE_ERROR", rec.pause_reason or "")

    def test_transient_blip_caught_at_t0(self):
        rec = run_one("tiered", "transient_blip", 0)
        self.assertEqual(rec.outcome, "acute_event_contained")
        self.assertEqual(rec.action_tick, 0)

    def test_rare_peak_storm_blocked(self):
        rec = run_one("tiered", "rare_peak_storm", 0)
        self.assertEqual(rec.outcome, "correct_pause_regression")
        self.assertIsNotNone(rec.action_tick)
        self.assertLessEqual(rec.action_tick, 7)

    def test_peak_envelope_blocks_storm_but_not_healthy_sketch(self):
        # 风暴场景：t0..3 全舰队 V1 基线；t4..7 全舰队切 V2
        # （工厂让两个高峰实例 i2/i7 变成 3%/12s 尖峰形态）。
        specs = build_specs("rare_peak_storm", 0)
        sim = Simulation(specs)
        col = Collector()
        for t in range(4):
            col.ingest_many(sim.step(t).reports)
        for iid in sim.order:
            sim.set_version(iid, V2)
        for t in range(4, 8):
            col.ingest_many(sim.step(t).reports)
        all_ids = list(sim.order)
        base = col.build_cohort(
            V1, tick_lo=0, tick_hi=3,
            expected=ExpectedCohort(V1, 10, expected_volume(sim, all_ids, 0, 3)),
        )
        cand = col.build_cohort(
            V2, tick_lo=4, tick_hi=7,
            expected=ExpectedCohort(V2, 10, expected_volume(sim, all_ids, 4, 7)),
        )
        res = GatePolicy().evaluate(cand, base)
        self.assertEqual(res.decision, "BLOCK",
                         msg="\n".join(f"{f.severity} {f.code}: {f.message}"
                                      for f in res.findings))
        block_codes = {f.code for f in res.block_findings}
        self.assertTrue(
            {"INSTANCE_Q99_SLO_BREACH", "INSTANCE_PEAK_REGRESSION",
             "Q999_REGRESSION_CONFIRMED", "Q99_REGRESSION_CONFIRMED"} & block_codes,
            msg=str(block_codes),
        )

        # 对照：健康 sketch 舰队的单实例抽样/草图扰动不得触发确认级高峰 BLOCK
        specs2 = build_specs("sketch_healthy", 0)
        sim2 = Simulation(specs2)
        col2 = Collector()
        for t in range(6):
            col2.ingest_many(sim2.step(t).reports)
        cand2 = col2.build_cohort(V1, tick_lo=3, tick_hi=5)
        base2 = col2.build_cohort(V1, tick_lo=0, tick_hi=2)
        res2 = GatePolicy().evaluate(cand2, base2)
        self.assertNotEqual(res2.decision, "BLOCK")
        self.assertFalse(
            [f for f in res2.block_findings if f.code.startswith("INSTANCE_")],
        )


if __name__ == "__main__":
    unittest.main()
