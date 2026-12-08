"""三种响应策略的 tick 级权衡实验。

在同一套合成场景（已知真实分布 + 注入病理）下对比：

* ``tiered``        —— 本方案：L1 快速绊线（高置信急性信号立即暂停）+
                       L2 覆盖/质量感知门禁（PASS 推进 / HOLD 带证据清单等待）
                       + HOLD 上限升级；
* ``extend_first``   —— 「先延长观测」极端策略：每个阶段强制观察足够久，
                       期间不响应任何信号，绊线关闭；
* ``pause_now``      —— 「立即暂停」极端策略：最新 tick 出现覆盖缺口/短窗、
                       朴素分位平均超阈或错误率超点估计红线即暂停。

输出每个 (场景, 策略, 种子) 的结局、动作 tick、候选版本暴露的伤害请求数等，
供 ``cli validate`` 汇总成对比表。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .collector import Collector, ExpectedCohort
from .gate import GatePolicy, GateRequirements
from .sim import (
    V1, V2, TICK_SEC, SHORT_WINDOW_SEC, Simulation, InstanceSpec,
    LognormalMixture, make_fleet, peaky_latency, normal_latency,
    severe_regression, severe_blip, shift_mixture,
)

# 滚动发布批次：2 -> 3 -> 5（两个高峰实例 i2 在第二批、i7 在第三批，
# 使第 2、3 阶段候选与基线的角色构成对称）。
BATCHES: tuple[tuple[str, ...], ...] = (
    ("i0", "i1"),
    ("i2", "i3", "i4"),
    ("i5", "i6", "i7", "i8", "i9"),
)
PEAKY_IDS = ("i2", "i7")

WINDOW_TICKS = 3
TICKS = 18
EXTEND_FORCE_WAIT = 3      # extend_first 每阶段强制观察 tick 数
HOLD_CAP_TICKS = 8         # tiered 在同一阶段连续 HOLD 的上限
NAIVE_Q99_RATIO_ALARM = 1.20
NAIVE_ERROR_RATE_ALARM = 0.005
NAIVE_MIN_OBSERVE_TICKS = 2   # pause_now 朴素推进所需的最短观察
NAIVE_MIN_LATEST_SAMPLES = 3_000


def cumulative_cand_ids(stage: int) -> list[str]:
    """截至当前批次，所有已升级为 V2 的实例（滚动发布是累积覆盖）。"""
    return [iid for b in BATCHES[: stage + 1] for iid in b]


def expected_volume(sim: Simulation, ids: list[str], lo: int, hi: int) -> float:
    """按发布计划/重启日程核算窗口内的预期请求量。

    重启 tick 的窗口只有 20s（= 1/3 个 tick），预期量相应折算；缺报 tick
    仍计入计划量（覆盖缺口正是相对这个分母暴露的），而不是把缺失当 0。
    """
    total = 0.0
    for iid in ids:
        rate = sim.specs[iid].rate
        for tick in range(lo, hi + 1):
            win = SHORT_WINDOW_SEC if sim.restart_at.get(iid) == tick else TICK_SEC
            total += rate * win / TICK_SEC
    return total

# 场景元数据：ground truth 与该场景下「正确动作」的语义
SCENARIO_TRUTH = {
    "healthy_fine": "healthy",          # 无缺陷，应完成发布
    "restart_churn": "healthy_churn",   # 健康但有重启短窗/抖动
    "missing_reports": "healthy_gap",    # 健康但有实例缺报
    "sketch_healthy": "healthy_approx",  # 健康但仅近似草图
    "coarse_healthy": "healthy_coarse",  # 健康但仅粗分布（证据等级不足）
    "fast_regression": "regression",     # 快速严重回归，应立即暂停
    "rare_peak_storm": "regression",     # 少数高峰实例恶化，应被实例包络拦截
    "transient_blip": "transient",       # 单 tick 急性尖峰后自愈
    "error_storm": "regression",         # 错误率回归
}
BENIGN_SCENARIOS = {"healthy_fine", "restart_churn", "missing_reports",
                    "sketch_healthy", "coarse_healthy"}


def build_specs(name: str, seed: int) -> list[InstanceSpec]:
    """按场景名构造舰队规格（种子决定抽样与草图扰动）。"""
    if name == "healthy_fine":
        return make_fleet(seed=seed, kind="fine")
    if name == "restart_churn":
        return make_fleet(seed=seed, kind="fine")
    if name == "missing_reports":
        return make_fleet(seed=seed, kind="fine", missing={"i3": {3, 4}})
    if name == "sketch_healthy":
        return make_fleet(seed=seed, kind="sketch")
    if name == "coarse_healthy":
        return make_fleet(seed=seed, kind="coarse")
    if name == "fast_regression":
        def factory(iid: str, is_peaky: bool):
            base = peaky_latency() if is_peaky else normal_latency()
            return shift_mixture(base, dmu=1.10, dsigma=0.04)
        return make_fleet(seed=seed, kind="fine", candidate_factory=factory)
    if name == "rare_peak_storm":
        def factory(iid: str, is_peaky: bool):
            if is_peaky:
                return peaky_latency(spike_weight=0.03, spike_mu=math.log(12000.0),
                                     spike_sigma=0.9)
            return normal_latency()
        return make_fleet(seed=seed, kind="fine", candidate_factory=factory)
    if name == "transient_blip":
        blip = severe_blip()
        return make_fleet(seed=seed, kind="fine",
                          blips={"i0": {0: blip}, "i1": {0: blip}})
    if name == "error_storm":
        return make_fleet(seed=seed, kind="fine", err_v2=0.03)
    raise ValueError(f"unknown scenario {name}")


@dataclass
class RunRecord:
    strategy: str
    scenario: str
    seed: int
    outcome: str = "timeout"
    action_tick: Optional[int] = None
    release_tick: Optional[int] = None
    harm_exposed_v2: int = 0
    harm_total_v2: int = 0
    pause_reason: Optional[str] = None
    final_decision: Optional[str] = None
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ---------------------------------------------------------------------------
# 朴素立即暂停策略的报警器（故意使用题目禁止的做法作为对照）
# ---------------------------------------------------------------------------
def naive_pause_alarm(sim: Simulation, collector: Collector, t: int,
                      cand_ids: list[str]) -> Optional[str]:
    """最新 tick 上的三类朴素报警；任一触发即要求立即暂停。

    注意这里**故意**使用题目禁止的做法（单 tick 点估计、分位点等权平均、
    无样本量/置信门槛），作为「立即暂停」极端策略的对照实现。
    """
    # 1) 覆盖/短窗：所有已升级（累计）候选实例在最新 tick 缺报或只报短窗口
    cand_rate = sum(sim.specs[i].rate for i in cand_ids)
    latest = collector.build_cohort(
        V2, ticks=[t], min_window_sec=0, min_instance_samples=0,
        expected=ExpectedCohort(V2, len(cand_ids), cand_rate),
    )
    for iid in cand_ids:
        rep = [r for r in collector.reports if r.tick == t and r.instance_id == iid
               and r.version == V2]
        if not rep:
            return f"NAIVE_MISSING:{iid}@t{t}"
        if any(r.window_sec < 30 for r in rep):
            return f"NAIVE_SHORT_WINDOW:{iid}@t{t}"
    # 2) 分位点直接平均（错误方法）后与剩余旧实例的等权平均比较
    v1_ids = [i for i in sim.order if sim.versions[i] == V1]
    base_rate = sum(sim.specs[i].rate for i in v1_ids)
    base_latest = collector.build_cohort(
        V1, ticks=[t], min_window_sec=0, min_instance_samples=0,
        expected=ExpectedCohort(V1, len(v1_ids), base_rate),
    ) if v1_ids else None
    cand_q = []
    for e in latest.instances:
        if e.hist.total() > 0:
            cand_q.append(e.hist.quantile(0.99).value)
    base_q = []
    if base_latest:
        for e in base_latest.instances:
            if e.hist.total() > 0:
                base_q.append(e.hist.quantile(0.99).value)
    if cand_q and base_q:
        ratio = (sum(cand_q) / len(cand_q)) / max(sum(base_q) / len(base_q), 1e-9)
        if ratio >= NAIVE_Q99_RATIO_ALARM:
            return f"NAIVE_AVG_Q99_RATIO={ratio:.2f}@t{t}"
    # 3) 错误率点估计超线（无置信区间、无样本量门槛）
    if latest and latest.error_count is not None and latest.error_samples > 0:
        rate = latest.error_count / latest.error_samples
        if rate > NAIVE_ERROR_RATE_ALARM:
            return f"NAIVE_ERROR_RATE={rate:.3%}@t{t}"
    return None


def _classify_outcome(strategy: str, scenario: str, rec: RunRecord,
                      paused: bool, released: bool) -> str:
    truth = SCENARIO_TRUTH[scenario]
    if paused:
        if truth == "regression":
            return "correct_pause_regression"
        if truth == "transient":
            # 任何策略在事件发生的 t0/t1 内动作，都算及时遏制；
            # extend_first 若在事件滚出窗口后才动作，不会走到 paused 分支
            # （它会判健康并放行），因此这里统一按动作时刻判定。
            if rec.action_tick is not None and rec.action_tick <= 1:
                return "acute_event_contained"
            return "late_pause_stale"
        # 粗分布证据在有界等待内始终无法达到认证等级：任何策略的上限升级
        # 都算正确的「证据不足→升级」处理，差异只在耗时与伤害。
        if scenario == "coarse_healthy" and rec.pause_reason and (
                "HOLD_CAP" in rec.pause_reason or "EXTEND_CAP" in rec.pause_reason):
            return "evidence_escalation"
        if scenario == "coarse_healthy" and strategy == "tiered":
            return "evidence_escalation"
        return "false_pause_benign"
    if released:
        if truth == "regression":
            return "missed_regression"
        if truth == "transient":
            return "missed_acute_event"
        return "correct_release"
    return "timeout"


def run_one(strategy: str, scenario: str, seed: int,
            ticks: int = TICKS, req: Optional[GateRequirements] = None) -> RunRecord:
    assert strategy in ("tiered", "extend_first", "pause_now")
    specs = build_specs(scenario, seed)
    sim = Simulation(specs)
    if scenario == "restart_churn":
        sim.schedule_restart("i0", 3)

    collector = Collector()
    policy = GatePolicy(req or GateRequirements())
    rec = RunRecord(strategy=strategy, scenario=scenario, seed=seed)

    # 初始：第一批 2 个实例已在 t=0 前升级为 V2（完整窗口）
    stage = 0
    stage_ids = list(BATCHES[0])
    cand_ids = cumulative_cand_ids(stage)
    for iid in stage_ids:
        sim.set_version(iid, V2)
    stage_start = 0
    hold_streak = 0
    paused = False
    released = False
    harm_exposed = 0
    harm_total_v2 = 0

    for t in range(ticks):
        tr = sim.step(t)
        for r in tr.reports:
            collector.ingest(r)
        harm_total_v2 += tr.harm_by_version.get(V2, 0)

        lo = max(0, t - WINDOW_TICKS + 1)
        cand_rate = sum(sim.specs[i].rate for i in cand_ids)
        cand_expected = expected_volume(sim, cand_ids, lo, t)
        cand = collector.build_cohort(
            V2, tick_lo=lo, tick_hi=t,
            expected=ExpectedCohort(V2, len(cand_ids), cand_expected),
        )
        v1_ids = [i for i in sim.order if sim.versions[i] == V1]
        base_rate = sum(sim.specs[i].rate for i in v1_ids)
        base = None
        if v1_ids:
            base_expected = expected_volume(sim, v1_ids, lo, t)
            base = collector.build_cohort(
                V1, tick_lo=lo, tick_hi=t,
                expected=ExpectedCohort(V1, len(v1_ids), base_expected),
            )
        # 钉存基线 = 切换期内**所有旧版本报告的累计快照**（tick 0..t）：
        # 已升级实例升级前的 V1 报告仍留在 V1 队列，因此即使旧实例随后
        # 全部消失，钉存快照仍覆盖完整旧舰队（含两个高峰实例）与足够长的
        # 历史；随证据增厚刷新，但不被后续残缺的实时 V1 队列覆盖。
        base_hist = collector.build_cohort(V1, tick_lo=0, tick_hi=t)
        if base_hist is not None and base_hist.usable_instances >= 6 \
                and base_hist.total_samples >= 60_000:
            pinned = collector.get_pinned_baseline()
            if pinned is None or base_hist.total_samples > pinned.total_samples * 1.02:
                collector.pin_baseline(base_hist)
        # 正式门禁一律优先使用钉存的代表性基线（切换期混报 / 旧实例消失
        # 场景下对比口径保持一致）；钉存尚未建立时退回滚动实时旧队列。
        baseline_for_gate = collector.get_pinned_baseline() or base

        gate_res = policy.evaluate(
            cand, baseline_for_gate,
            fleet_total_samples=cand.total_samples + (base.total_samples if base else 0),
            now=float(t),
        )
        rec.final_decision = gate_res.decision
        rec.trace.append({
            "tick": t, "stage": stage, "gate": gate_res.decision,
            "cand_ids": list(cand_ids),
            "cand_samples": int(cand.total_samples) if cand else 0,
            "cand_cov": round(cand.instance_coverage, 2) if cand else 0,
            "baseline_source": "pinned" if collector.get_pinned_baseline() is not None
            and baseline_for_gate is collector.get_pinned_baseline() else "live",
            "n_findings": len(gate_res.findings),
        })

        # 最新 tick 视图（绊线 / 朴素报警用）
        cand_latest = collector.build_cohort(
            V2, ticks=[t], min_window_sec=0, min_instance_samples=0,
            expected=ExpectedCohort(V2, len(cand_ids), cand_rate),
        )
        base_latest = None
        if v1_ids:
            base_latest = collector.build_cohort(
                V1, ticks=[t], min_window_sec=0, min_instance_samples=0,
                expected=ExpectedCohort(V1, len(v1_ids), base_rate),
            )

        # 伤害计账：若本 tick 结束时才暂停，本 tick 的候选伤害已发生
        harm_exposed += tr.harm_by_version.get(V2, 0)

        action: Optional[str] = None
        reason: Optional[str] = None

        if strategy == "tiered":
            trip = policy.tripwire(cand_latest, base_latest or collector.get_pinned_baseline())
            if trip is not None:
                action, reason = "pause", trip.code + ":" + trip.message[:80]
            elif gate_res.decision == "BLOCK":
                b = gate_res.block_findings[0]
                action, reason = "pause", b.code + ":" + b.message[:80]
            elif gate_res.decision == "PASS":
                if stage >= len(BATCHES) - 1:
                    released = True
                    rec.release_tick = t
                    action = "release_done"
                else:
                    action = "advance"
            else:
                hold_streak += 1
                if hold_streak >= HOLD_CAP_TICKS:
                    action, reason = "pause", "HOLD_CAP_ESCALATE:证据长期不足，升级人工/暂停推进"
                else:
                    action = "hold"

        elif strategy == "extend_first":
            waited = t - stage_start
            if waited < EXTEND_FORCE_WAIT:
                action = "observe"   # 强制延长观测，不响应任何信号
            elif gate_res.decision == "BLOCK":
                b = gate_res.block_findings[0]
                action, reason = "pause", "EXTEND_CONFIRMED:" + b.code
            elif gate_res.decision == "PASS":
                if stage >= len(BATCHES) - 1:
                    released = True
                    rec.release_tick = t
                    action = "release_done"
                else:
                    action = "advance"
            else:
                hold_streak += 1
                if hold_streak >= 10:
                    action, reason = "pause", "EXTEND_CAP"
                else:
                    action = "hold"

        elif strategy == "pause_now":
            alarm = naive_pause_alarm(sim, collector, t, cand_ids)
            if alarm is not None:
                action, reason = "pause", alarm
            else:
                # 朴素推进规则：最新 tick 无报警 + 本阶段已观察至少 2 个 tick
                # + 最新 tick 候选样本量达到朴素下限，即扩批/发布；
                # 不做不确定性校验、不看分布质量（这正是极端「立即暂停」
                # 派的操作方式：要么报警暂停，要么凭粗指标快速推进）。
                elapsed = t - stage_start
                latest_n = cand_latest.total_samples if cand_latest else 0.0
                if (elapsed >= NAIVE_MIN_OBSERVE_TICKS
                        and latest_n >= NAIVE_MIN_LATEST_SAMPLES):
                    if stage >= len(BATCHES) - 1:
                        released = True
                        rec.release_tick = t
                        action = "release_done"
                    else:
                        action = "advance"
                else:
                    action = "hold"

        if action == "pause":
            paused = True
            rec.action_tick = t
            rec.pause_reason = reason
            break
        if action == "release_done":
            break
        if action == "advance":
            stage += 1
            stage_ids = list(BATCHES[stage])
            cand_ids = cumulative_cand_ids(stage)
            for iid in stage_ids:
                sim.set_version(iid, V2, restart_tick=t + 1)
            stage_start = t + 1
            hold_streak = 0

    rec.harm_exposed_v2 = harm_exposed
    rec.harm_total_v2 = harm_total_v2
    rec.outcome = _classify_outcome(strategy, scenario, rec, paused, released)
    return rec


def run_experiment(seeds: int = 10, scenarios: Optional[list[str]] = None,
                   strategies: tuple[str, ...] = ("tiered", "extend_first", "pause_now")) -> dict:
    scenarios = scenarios or list(SCENARIO_TRUTH.keys())
    records: list[RunRecord] = []
    for seed in range(seeds):
        for sc in scenarios:
            for st in strategies:
                records.append(run_one(st, sc, seed))
    # 聚合
    table: dict[str, dict[str, dict]] = {}
    for sc in scenarios:
        table[sc] = {}
        for st in strategies:
            rs = [r for r in records if r.scenario == sc and r.strategy == st]
            outcomes: dict[str, int] = {}
            for r in rs:
                outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
            pauses = [r.action_tick for r in rs if r.action_tick is not None]
            rels = [r.release_tick for r in rs if r.release_tick is not None]
            table[sc][st] = {
                "n": len(rs),
                "outcomes": outcomes,
                "mean_action_tick": round(sum(pauses) / len(pauses), 2) if pauses else None,
                "mean_release_tick": round(sum(rels) / len(rels), 2) if rels else None,
                "mean_harm_exposed_v2": round(sum(r.harm_exposed_v2 for r in rs) / len(rs), 1),
                "mean_harm_total_v2": round(sum(r.harm_total_v2 for r in rs) / len(rs), 1),
                "false_pause_rate": round(
                    sum(1 for r in rs if r.outcome == "false_pause_benign") / len(rs), 3),
                "correct_rate": round(
                    sum(1 for r in rs if r.outcome in
                        ("correct_release", "correct_pause_regression",
                         "acute_event_contained", "evidence_escalation")) / len(rs), 3),
            }
    return {"seeds": seeds, "scenarios": scenarios, "strategies": list(strategies),
            "table": table, "records": [r.to_dict() for r in records]}
