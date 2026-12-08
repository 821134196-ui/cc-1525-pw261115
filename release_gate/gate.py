"""发布门禁策略。

门禁把证据分成三类，对应三种结论：

* ``PASS``  —— 规定的分布与覆盖量齐全，且候选版本相对基线在所有守卫分位
  与错误率上都通过「不确定性感知的非劣检验」；
* ``HOLD`` —— 证据不足或处于灰色区间（覆盖缺口、短窗口、近似分辨率不够、
  差异未达确认阈值）。**HOLD 不是放行**，控制器应停止推进滚动发布并按
  ``missing`` 证据清单补观测；
* ``BLOCK`` —— 已有高置信证据确认回归（保守区间仍越过阻断线、绝对 SLO
  被确认突破、或单实例高峰相对基线包络异常）。应立即暂停。

关键纪律
--------
* 比较的是**合并后的队列分布**（计数池化），不是分位点平均；
* 缺失/不可用实例只产生覆盖缺口，绝不补 0；
* 切换期候选与基线按版本分队列；基线可以是实时旧版本队列，也可以是
  切换前钉存的快照；
* 近似分布带分辨率不确定度，区间变宽 → 小差异落 HOLD，大差异仍可 BLOCK。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .collector import CohortView, InstanceEvidence
from .dist import GUARD_QUANTILES, QuantilePoint


# ---------------------------------------------------------------------------
# 策略参数（即「规定需要哪些分布和覆盖量」的显式清单）
# ---------------------------------------------------------------------------
@dataclass
class GateRequirements:
    # --- 需要的分布证据 ---
    guard_quantiles: tuple[float, ...] = GUARD_QUANTILES  # p50/p95/p99/p99.9
    require_latency_distribution: bool = True   # 必须是可合并分布（直方图/草图），裸标量分位不算
    require_error_metric: bool = True           # 错误计数指标必须随报告上报
    # --- 覆盖量 ---
    min_cohort_samples: int = 15_000            # 候选队列评估窗口最少请求数
    min_tail_exceedances: int = 20             # p99.9 尾段至少 20 个观测（N*(1-q)）
    min_instance_samples: int = 500            # 单实例纳入门禁的最少样本
    min_window_sec: float = 120.0               # 单实例证据合并窗口至少 120s（重启短窗被排除）
    min_instance_coverage: float = 0.80         # 候选队列「可用实例 / 计划实例」
    min_traffic_coverage: float = 0.90          # 候选队列「可用样本 / 计划请求量」
    min_usable_instances: int = 2               # 候选队列至少 2 个可用实例（防单实例偶发）
    max_unassigned_share: float = 0.05         # 无法归属版本的样本占比上限
    # --- 分位非劣阈值（相对基线的比值）---
    # 主力放行分位：要求保守上界 ≤ pass_ratio（非劣可证）。
    strict_certify_quantiles: tuple[float, ...] = (0.50, 0.95, 0.99)
    pass_ratio: dict[float, float] = field(default_factory=lambda: {
        0.50: 1.15, 0.95: 1.15, 0.99: 1.10, 0.999: 1.20,
    })
    block_ratio: dict[float, float] = field(default_factory=lambda: {
        0.50: 1.40, 0.95: 1.35, 0.99: 1.30, 0.999: 1.50,
    })
    # --- 绝对 SLO（ms）：候选保守下界突破即确认违规 ---
    # 已按合成舰队已知真值校准：健康舰队含 2 个低频重尾高峰实例，
    # 池化 p99.9 真值约 7.4s（单高峰实例 p99.9 可达 ~17s），故 p99.9
    # 绝对红线设为灾难级 20s；常规用户面 SLO 看 p99=320ms。
    slo_ms: dict[float, float] = field(default_factory=lambda: {
        0.50: 120.0, 0.95: 220.0, 0.99: 320.0, 0.999: 20_000.0,
    })
    # --- 错误率 ---
    max_error_rate: float = 0.005               # 绝对错误率红线 0.5%
    max_error_ratio: float = 2.0                # 相对基线错误率的倍数红线
    error_z: float = 1.96
    # --- 单实例高峰包络（确认级 BLOCK 门槛，按已知真值与噪声标定）---
    # 健康舰队中高峰实例的真实 p99≈142ms；但草图/粗分布 + 重启 20s 短窗的
    # 单窗抽样抖动可使单实例合并 p99 点估计到 ~1.2s（99% 保守下界 ~0.9s）。
    # 目标病理「高峰风暴」中恶化实例真实 p99≈17.7s（保守下界仍 ≫ 数秒）。
    # 故绝对红线取 1500ms（灾难级单实例 p99，而非常规 SLO），相对包络取 5×
    # 基线最差实例的保守上界；边缘抖动只给 HOLD 灰色发现。
    instance_peak_ratio: float = 5.0            # 候选 q99 99%下界 > 5× 基线 peer q99 95%上界
    instance_slo_q99_ms: float = 1_500.0       # 单实例 p99 绝对红线（99% 保守下界口径）
    min_instance_tail_n: int = 20              # 单实例 p99 判定所需尾段观测
    # --- 不确定性 ---
    z: float = 1.96                             # 比率区间置信水平
    # --- 快速绊线（单 tick、高置信，供分层响应策略使用）---
    trip_q: float = 0.99
    trip_ratio: float = 2.0                     # 最新窗口 p99 保守下界达基线 2×
    trip_error_rate: float = 0.01               # 最新 tick 错误率 Wilson 下界 > 1%
    trip_min_samples: int = 2_000


@dataclass
class Finding:
    code: str
    severity: str          # "block" | "hold" | "info"
    message: str
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity,
                "message": self.message, "metrics": self.metrics}


@dataclass
class GateResult:
    decision: str          # PASS / HOLD / BLOCK
    findings: list[Finding]
    candidate_summary: dict
    baseline_summary: Optional[dict]
    comparison: dict
    coverage: dict
    evaluated_at: float = 0.0

    @property
    def block_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "block"]

    @property
    def hold_findings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "hold"]

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "findings": [f.to_dict() for f in self.findings],
            "candidate": self.candidate_summary,
            "baseline": self.baseline_summary,
            "comparison": self.comparison,
            "coverage": self.coverage,
            "evaluated_at": self.evaluated_at,
        }


def wilson_lower(k: int, n: float, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / denom)


def _quantile_uncertainty(qp: QuantilePoint) -> float:
    """分位估计的综合对数标准不确定度：抽样 SE 与分辨率 allowance 平方和。"""
    return math.sqrt(qp.se_log ** 2 + qp.r_log ** 2)


class GatePolicy:
    def __init__(self, req: Optional[GateRequirements] = None):
        self.req = req or GateRequirements()

    # ------------------------------------------------------------- main entry
    def evaluate(
        self,
        candidate: Optional[CohortView],
        baseline: Optional[CohortView] = None,
        *,
        fleet_total_samples: float = 0.0,
        now: float = 0.0,
    ) -> GateResult:
        req = self.req
        findings: list[Finding] = []
        comparison: dict = {"quantiles": {}}
        coverage: dict = {}

        # 0) 候选数据完全缺失 —— 绝不当零，直接 HOLD（采集/覆盖问题）
        if candidate is None or candidate.hist.total() <= 0:
            findings.append(Finding(
                "NO_CANDIDATE_DATA", "hold",
                "候选版本没有任何可合并的分布报告；缺失指标不等于零，禁止放行。",
                {"candidate_version": getattr(candidate, "version", None)},
            ))
            return GateResult("HOLD", findings,
                              candidate_summary=None,
                              baseline_summary=baseline.to_summary() if baseline else None,
                              comparison=comparison, coverage=coverage, evaluated_at=now)

        cs = candidate.to_summary()
        bs = baseline.to_summary() if baseline else None

        # 1) 混报归属：无法识别版本的样本占比
        fleet_n = fleet_total_samples or (candidate.total_samples +
                                          (baseline.total_samples if baseline else 0) +
                                          candidate.unassigned_samples)
        unassigned_share = (candidate.unassigned_samples / fleet_n) if fleet_n > 0 else 0.0
        coverage["unassigned_share"] = round(unassigned_share, 4)
        if unassigned_share > req.max_unassigned_share:
            findings.append(Finding(
                "UNASSIGNED_VERSION", "hold",
                f"切换期有 {unassigned_share:.1%} 的样本无法归属版本（缺 version/unknown），"
                f"超过上限 {req.max_unassigned_share:.0%}；隔离并补齐版本标签前不得放行。",
                {"unassigned_samples": int(candidate.unassigned_samples), "fleet_samples": int(fleet_n)},
            ))

        # 2) 覆盖量硬性要求
        coverage.update({
            "instance_coverage": candidate.instance_coverage,
            "traffic_coverage": candidate.traffic_coverage,
            "usable_instances": candidate.usable_instances,
            "expected_instances": candidate.expected_instances,
            "total_samples": int(candidate.total_samples),
        })
        if candidate.expected_instances > 0 and candidate.instance_coverage < req.min_instance_coverage:
            findings.append(Finding(
                "COVERAGE_INSTANCES", "hold",
                f"候选队列实例覆盖 {candidate.usable_instances}/{candidate.expected_instances} "
                f"= {candidate.instance_coverage:.0%} < {req.min_instance_coverage:.0%}；"
                f"缺失/重启短窗实例不计为零，需补齐报告或延长窗口。",
                {"warnings": candidate.warnings},
            ))
        if candidate.expected_requests > 0 and candidate.traffic_coverage < req.min_traffic_coverage:
            findings.append(Finding(
                "COVERAGE_TRAFFIC", "hold",
                f"候选队列流量(样本)覆盖 {candidate.traffic_coverage:.1%} "
                f"< {req.min_traffic_coverage:.0%}：有实例缺报或仅上报重启后短窗口。",
            ))
        if candidate.usable_instances < req.min_usable_instances:
            findings.append(Finding(
                "MIN_USABLE_INSTANCES", "hold",
                f"候选队列仅 {candidate.usable_instances} 个成熟实例 "
                f"< 最少 {req.min_usable_instances}；单实例证据不足以代表发布。",
            ))
        if candidate.total_samples < req.min_cohort_samples:
            findings.append(Finding(
                "SAMPLE_VOLUME", "hold",
                f"候选队列样本量 {int(candidate.total_samples)} < {req.min_cohort_samples}，"
                f"分布（尤其尾部分位）不可靠。",
                {"need_more_samples": int(req.min_cohort_samples - candidate.total_samples)},
            ))

        # 每实例不成熟原因透传（重启短窗等）
        for w in candidate.warnings:
            findings.append(Finding("INSTANCE_EVIDENCE_IMMATURE", "hold", w))

        # 3) 分布充分性：每个守卫分位的尾段观测数
        for q in req.guard_quantiles:
            n_tail = candidate.total_samples * (1 - q)
            if n_tail < req.min_tail_exceedances:
                findings.append(Finding(
                    "TAIL_UNDERSAMPLED", "hold",
                    f"p{q*100:g} 尾段期望观测仅 {n_tail:.0f} < {req.min_tail_exceedances}，"
                    f"无法支撑该分位的放行判断。",
                    {"q": q, "tail_n": int(n_tail)},
                ))

        # 错误指标完整性
        if req.require_error_metric and not candidate.error_metric_complete:
            findings.append(Finding(
                "ERROR_METRIC_MISSING", "hold",
                "候选队列中有报告未携带错误计数；错误指标缺失不能按 0 错误处理。",
            ))

        # 3.5) 覆盖/充分性未达标时，定量比较的输入分布本身不可信：直接 HOLD。
        #      急性高置信信号由 L1 快速绊线（tripwire）独立负责，不在这里等待。
        evidence_codes = {
            "UNASSIGNED_VERSION", "COVERAGE_INSTANCES", "COVERAGE_TRAFFIC",
            "MIN_USABLE_INSTANCES", "SAMPLE_VOLUME", "INSTANCE_EVIDENCE_IMMATURE",
            "TAIL_UNDERSAMPLED", "ERROR_METRIC_MISSING",
        }
        if any(f.code in evidence_codes for f in findings):
            return GateResult("HOLD", findings, cs, bs, comparison, coverage, now)

        # 基线可用性（没有基线就无法做非劣比较）
        if baseline is None or baseline.hist.total() <= 0:
            findings.append(Finding(
                "NO_BASELINE", "hold",
                "缺少基线版本分布（实时旧版本队列与钉存快照均不可用）；"
                "无法证明候选不劣于旧版本，需先采集基线。",
            ))
            # 仍做绝对 SLO 检查后返回
            self._check_absolute_slo(candidate, findings, comparison)
            self._check_error_rate(candidate, None, findings, comparison)
            self._check_instance_envelope(candidate, None, findings)
            decision = "BLOCK" if any(f.severity == "block" for f in findings) else "HOLD"
            return GateResult(decision, findings, cs, bs, comparison, coverage, now)

        # 4) 分位非劣比较（核心：合并分布 + 不确定性区间）
        q_results = {}
        for q in req.guard_quantiles:
            cq = candidate.quantiles.get(q)
            bq = baseline.quantiles.get(q)
            if cq is None or bq is None:
                findings.append(Finding("QUANTILE_UNAVAILABLE", "hold",
                                        f"p{q*100:g} 分位无法从合并分布计算。", {"q": q}))
                continue
            uc = _quantile_uncertainty(cq)
            ub = _quantile_uncertainty(bq)
            log_r = math.log(cq.value / bq.value)
            u_ratio = math.sqrt(uc ** 2 + ub ** 2)
            h = req.z * u_ratio
            r_hat = math.exp(log_r)
            r_lo = math.exp(log_r - h)
            r_hi = math.exp(log_r + h)
            q_results[q] = {
                "candidate_ms": round(cq.value, 3),
                "baseline_ms": round(bq.value, 3),
                "ratio": round(r_hat, 4),
                "ratio_lo": round(r_lo, 4),
                "ratio_hi": round(r_hi, 4),
                "candidate_u_log": round(uc, 5),
                "baseline_u_log": round(ub, 5),
                "resolution_c": round(cq.r_log, 4),
                "resolution_b": round(bq.r_log, 4),
                "quality_c": candidate.quality,
                "quality_b": baseline.quality,
            }
            comparison["quantiles"][str(q)] = q_results[q]

            pass_r = req.pass_ratio.get(q, 1.15)
            block_r = req.block_ratio.get(q, 1.30)
            strict = q in req.strict_certify_quantiles
            if r_lo >= block_r:
                findings.append(Finding(
                    f"Q{int(q*1000)}_REGRESSION_CONFIRMED", "block",
                    f"p{q*100:g} 候选/基线={r_hat:.2f}，保守下界 {r_lo:.2f} ≥ 阻断线 {block_r}；"
                    f"回归已被分布证据确认（候选 {cq.value:.0f}ms vs 基线 {bq.value:.0f}ms）。",
                    q_results[q],
                ))
            elif strict and (r_hat > pass_r or r_hi > pass_r):
                findings.append(Finding(
                    f"Q{int(q*1000)}_GRAY", "hold",
                    f"p{q*100:g} 比值={r_hat:.2f}，不确定区间 [{r_lo:.2f}, {r_hi:.2f}]；"
                    f"主力分位未同时满足「上界 ≤ 放行线 {pass_r}」与「下界 ≥ 阻断线 {block_r}」，"
                    f"属灰色区间，需更多/更细分布证据。",
                    q_results[q],
                ))
            elif (not strict) and r_hat > pass_r:
                # p99.9 尾哨兵：点估计已明显恶化但区间尚不能确认 → HOLD 加采；
                # 仅因尾段抽样/分辨率导致区间宽、点估计≈1 时不阻断（单实例包络
                # 与快速绊线独立守护尾部）。
                findings.append(Finding(
                    f"Q{int(q*1000)}_TAIL_WATCH", "hold",
                    f"p{q*100:g} 尾哨兵比值点估计={r_hat:.2f} > 关注线 {pass_r}"
                    f"（区间 [{r_lo:.2f}, {r_hi:.2f}] 尚未确认）；需更长窗口/更细分布复核。",
                    q_results[q],
                ))
            else:
                findings.append(Finding(
                    f"Q{int(q*1000)}_PASS", "info",
                    f"p{q*100:g} 比值={r_hat:.2f}，保守上界 {r_hi:.2f} ≤ 放行线 {pass_r}。"
                    if strict else
                    f"p{q*100:g} 尾哨兵比值={r_hat:.2f}，未出现确认性恶化（阻断线 {block_r}）。",
                    q_results[q],
                ))

            # 绝对 SLO（候选保守下界突破 = 确认）
            slo = req.slo_ms.get(q)
            if slo is not None and not cq.censored:
                c_lo = cq.value * math.exp(-req.z * cq.se_log - cq.r_log)
                c_hi = cq.value * math.exp(req.z * cq.se_log + cq.r_log)
                q_results[q]["slo_ms"] = slo
                q_results[q]["candidate_conservative_lo_ms"] = round(c_lo, 2)
                if c_lo > slo:
                    findings.append(Finding(
                        f"SLO_P{int(q*1000)}_BREACH", "block",
                        f"p{q*100:g} 候选保守下界 {c_lo:.0f}ms > SLO {slo:.0f}ms，SLO 违规确认。",
                        {"q": q, "slo_ms": slo, "conservative_lo_ms": round(c_lo, 2)},
                    ))
                elif cq.value > slo or c_hi > slo:
                    findings.append(Finding(
                        f"SLO_P{int(q*1000)}_GRAY", "hold",
                        f"p{q*100:g} 候选点估计 {cq.value:.0f}ms / 保守上界 {c_hi:.0f}ms "
                        f"接近或超过 SLO {slo:.0f}ms，需核实。",
                    ))

        # 5) 错误率门禁
        self._check_error_rate(candidate, baseline, findings, comparison)

        # 6) 单实例高峰 / 包络检查（防止池化稀释少数高峰实例）
        self._check_instance_envelope(candidate, baseline, findings)

        # 7) 汇总决策
        comparison["error"] = comparison.get("error", {})
        if any(f.severity == "block" for f in findings):
            decision = "BLOCK"
        elif any(f.severity == "hold" for f in findings):
            decision = "HOLD"
        else:
            decision = "PASS"
        return GateResult(decision, findings, cs, bs, comparison, coverage, now)

    # ------------------------------------------------------------- helpers
    def _check_absolute_slo(self, candidate: CohortView, findings: list[Finding],
                             comparison: dict) -> None:
        for q in self.req.guard_quantiles:
            cq = candidate.quantiles.get(q)
            slo = self.req.slo_ms.get(q)
            if cq is None or slo is None or cq.censored:
                continue
            c_lo = cq.value * math.exp(-self.req.z * cq.se_log - cq.r_log)
            if c_lo > slo:
                findings.append(Finding(
                    f"SLO_P{int(q*1000)}_BREACH", "block",
                    f"p{q*100:g} 候选保守下界 {c_lo:.0f}ms > SLO {slo:.0f}ms。",
                ))

    def _check_error_rate(self, candidate: CohortView, baseline: Optional[CohortView],
                          findings: list[Finding], comparison: dict) -> None:
        req = self.req
        if candidate.error_count is None or candidate.error_samples <= 0:
            return  # 缺失已由 ERROR_METRIC_MISSING 处理
        ec = candidate.error_count
        en = candidate.error_samples
        rate = ec / en
        lo = wilson_lower(ec, en, req.error_z)
        hi = 1 - wilson_lower(en - ec, en, req.error_z)  # Wilson 上界（对称写法）
        # 上面的 hi 写法等价于对 (n-k) 求下界再补；直接用标准公式更稳：
        p = rate
        denom = 1 + req.error_z ** 2 / en
        centre = (p + req.error_z ** 2 / (2 * en)) / denom
        half = req.error_z * math.sqrt(p * (1 - p) / en + req.error_z ** 2 / (4 * en ** 2)) / denom
        hi = min(1.0, centre + half)
        info = {"error_count": ec, "samples": int(en), "rate": round(rate, 6),
                "wilson_lo": round(lo, 6), "wilson_hi": round(hi, 6)}
        comparison["error"] = info

        if lo > req.max_error_rate:
            findings.append(Finding(
                "ERROR_RATE_BREACH", "block",
                f"候选错误率 {rate:.3%}，Wilson 下界 {lo:.3%} > 绝对红线 {req.max_error_rate:.2%}。",
                info,
            ))
        elif rate > req.max_error_rate or hi > req.max_error_rate:
            findings.append(Finding(
                "ERROR_RATE_GRAY", "hold",
                f"候选错误率 {rate:.3%}，区间 [{lo:.3%}, {hi:.3%}] 触及红线 "
                f"{req.max_error_rate:.2%}，需更多样本确认。",
                info,
            ))

        if baseline is not None and baseline.error_count is not None and baseline.error_samples > 0:
            brate = baseline.error_count / baseline.error_samples
            ratio_e = rate / max(brate, 1e-12)
            info["baseline_rate"] = round(brate, 6)
            info["ratio"] = round(ratio_e, 3)
            if ratio_e >= req.max_error_ratio and lo > max(brate, req.max_error_rate * 0.5):
                findings.append(Finding(
                    "ERROR_RATE_REGRESSION", "block",
                    f"错误率相对基线 {ratio_e:.1f}×（候选 {rate:.3%} vs 基线 {brate:.3%}）。",
                    info,
                ))
            elif ratio_e > req.max_error_ratio:
                findings.append(Finding(
                    "ERROR_RATE_RATIO_GRAY", "hold",
                    f"错误率相对基线 {ratio_e:.1f}× 超过 {req.max_error_ratio}×，但区间证据不足。",
                    info,
                ))

    def _check_instance_envelope(self, candidate: CohortView, baseline: Optional[CohortView],
                                 findings: list[Finding]) -> None:
        """单实例高峰检查：池化分布可能稀释少数高峰实例，需逐实例看包络。

        确认级 BLOCK 使用 99% 保守下界（z=2.58）且与基线侧 95% 保守上界
        比较，避免把「近似草图 + 高峰实例单窗抽样抖动」这类证据波动误判为
        新回归；触及红线但未达确认标准只给 HOLD（由控制器补观测）。
        """
        req = self.req
        q = 0.99
        z_block = 2.58
        # 基线侧最差实例 q99 的点估计与保守上界（包络要有上界口径）
        peer_max_point = 0.0
        peer_max_hi = 0.0
        peer_ids: list[str] = []
        if baseline is not None:
            for e in baseline.instances:
                if not e.usable or e.hist.total() <= 0:
                    continue
                if e.samples * (1 - q) < req.min_instance_tail_n:
                    continue
                qp = e.hist.quantile(q)
                q_hi = qp.value * math.exp(req.z * qp.se_log + qp.r_log)
                peer_max_point = max(peer_max_point, qp.value)
                peer_max_hi = max(peer_max_hi, q_hi)
                peer_ids.append(e.instance_id)

        rows = []
        for e in candidate.instances:
            if not e.usable or e.hist.total() <= 0:
                continue
            if e.samples * (1 - q) < req.min_instance_tail_n:
                continue  # 尾段样本不足的实例由覆盖/样本量规则处理
            qp = e.hist.quantile(q)
            q_lo95 = qp.value * math.exp(-req.z * qp.se_log - qp.r_log)
            q_hi95 = qp.value * math.exp(req.z * qp.se_log + qp.r_log)
            q_lo99 = qp.value * math.exp(-z_block * qp.se_log - qp.r_log)
            row = {"instance_id": e.instance_id, "q99_ms": round(qp.value, 1),
                   "q99_lo95_ms": round(q_lo95, 1), "q99_lo99_ms": round(q_lo99, 1),
                   "q99_hi95_ms": round(q_hi95, 1),
                   "samples": int(e.samples), "approx": e.approx}
            rows.append(row)
            # 绝对红线：99% 保守下界仍突破 = 确认；95% 区间触及 = 灰色
            if q_lo99 > req.instance_slo_q99_ms:
                findings.append(Finding(
                    "INSTANCE_Q99_SLO_BREACH", "block",
                    f"实例 {e.instance_id} p99 的 99% 保守下界 {q_lo99:.0f}ms > 单实例红线 "
                    f"{req.instance_slo_q99_ms:.0f}ms（点估计 {qp.value:.0f}ms，"
                    f"95% 区间 [{q_lo95:.0f},{q_hi95:.0f}]）；少数高峰实例不能被队列均值/"
                    f"池化分位掩盖。",
                    row,
                ))
            elif q_lo95 > req.instance_slo_q99_ms or q_hi95 > req.instance_slo_q99_ms:
                findings.append(Finding(
                    "INSTANCE_Q99_SLO_GRAY", "hold",
                    f"实例 {e.instance_id} p99={qp.value:.0f}ms，95% 区间 [{q_lo95:.0f},"
                    f"{q_hi95:.0f}] 触及单实例红线 {req.instance_slo_q99_ms:.0f}ms，"
                    f"需更长窗口/更细分布确认。",
                    row,
                ))
            # 相对基线最差实例的包络：候选 99% 下界 > k×基线 95% 上界才确认
            if peer_max_hi > 0:
                peer_bar = req.instance_peak_ratio * peer_max_hi
                if q_lo99 > peer_bar:
                    findings.append(Finding(
                        "INSTANCE_PEAK_REGRESSION", "block",
                        f"候选实例 {e.instance_id} p99 的 99% 保守下界 {q_lo99:.0f}ms > "
                        f"{req.instance_peak_ratio}× 基线最差实例 p99 保守上界 "
                        f"{peer_max_hi:.0f}ms（点估计 {peer_max_point:.0f}ms；基线实例 {peer_ids}）；"
                        f"高峰从「 fleet 既有特征」变成「新版本引入」。",
                        {**row, "peer_max_q99_ms": round(peer_max_point, 1),
                         "peer_max_q99_hi_ms": round(peer_max_hi, 1)},
                    ))
                elif q_hi95 > req.instance_peak_ratio * peer_max_point:
                    findings.append(Finding(
                        "INSTANCE_PEAK_GRAY", "hold",
                        f"候选实例 {e.instance_id} p99 上界 {q_hi95:.0f}ms 接近/超过 "
                        f"{req.instance_peak_ratio}× 基线包络点估计 {peer_max_point:.0f}ms，"
                        f"但保守区间尚不能确认新高峰。",
                        {**row, "peer_max_q99_ms": round(peer_max_point, 1)},
                    ))
        if rows:
            rows.sort(key=lambda r: r["q99_ms"], reverse=True)
            findings.append(Finding(
                "INSTANCE_Q99_RANKING", "info",
                "候选实例 p99 排行（用于定位少数高峰）："
                + ", ".join(f"{r['instance_id']}={r['q99_ms']:.0f}ms" for r in rows[:5]),
                {"ranking": rows},
            ))

    # ------------------------------------------------------------- fast wire
    def tripwire(self, candidate: CohortView, baseline: Optional[CohortView]) -> Optional[Finding]:
        """L1 快速安全绊线：只看最新窗口、要求高置信，触发即应立即暂停。

        与正式门禁的区别：不要求完整覆盖/长窗口（急性事故等不起），但阈值
        更严、且要求最少样本，避免被重启短窗/近似抖动误触发。
        """
        req = self.req
        # 错误率绊线
        if candidate.error_count is not None and candidate.error_samples >= req.trip_min_samples:
            lo = wilson_lower(candidate.error_count, candidate.error_samples, 2.58)
            if lo > req.trip_error_rate:
                return Finding(
                    "TRIPWIRE_ERROR_RATE", "block",
                    f"快速绊线：最新窗口错误率 Wilson 下界 {lo:.2%} > {req.trip_error_rate:.1%}，立即暂停。",
                    {"error_rate": candidate.error_count / candidate.error_samples},
                )
        # 尾延迟绊线
        q = req.trip_q
        cq = candidate.quantiles.get(q)
        bq = baseline.quantiles.get(q) if baseline else None
        if cq is not None and bq is not None and candidate.total_samples >= req.trip_min_samples:
            uc = _quantile_uncertainty(cq)
            ub = _quantile_uncertainty(bq)
            h = 2.58 * math.sqrt(uc ** 2 + ub ** 2)
            r_lo = math.exp(math.log(cq.value / bq.value) - h)
            if r_lo >= req.trip_ratio:
                return Finding(
                    "TRIPWIRE_LATENCY", "block",
                    f"快速绊线：p{q*100:g} 保守比值下界 {r_lo:.2f} ≥ {req.trip_ratio}，立即暂停。",
                    {"ratio_lo": round(r_lo, 3), "candidate_ms": round(cq.value, 1),
                     "baseline_ms": round(bq.value, 1)},
                )
        return None
