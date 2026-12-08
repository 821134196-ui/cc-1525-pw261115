"""测试指标采集器。

职责
----
1. 接收各实例的 :class:`DistributionReport`，按 ``(tick, instance_id, version)``
   留存；切换期同一实例在升级前后的报告分别归入不同版本队列，绝不混池。
2. 按评估窗口（若干 tick）把同一版本队列内的报告**合并分布**（计数相加 /
   重分箱后相加），得到队列级 :class:`Histogram` 与分位估计。
3. 核算覆盖量：实例覆盖率、流量/样本覆盖率、每实例窗口时长与样本量成熟度、
   错误指标完整性。缺失实例只出现在覆盖缺口里，不产生任何指标值。
4. 提供基线快照钉存：切换完成、旧版本实例全部消失后，用切换期间采集到的
   充分覆盖的旧版本分布作为对比基线。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .dist import CANON_EDGES, GUARD_QUANTILES, Histogram, QuantilePoint
from .reports import DistributionReport


@dataclass
class ExpectedCohort:
    """发布计划中某版本队列的应有规模（来自服务发现 / 滚动计划 / LB 配额）。"""

    version: str
    instances: int = 0
    expected_requests: float = 0.0   # 评估窗口内预期总请求数（用于流量覆盖）
    traffic_share: float = 1.0       # 该队列占总流量比例（切换期 < 1）


@dataclass
class InstanceEvidence:
    instance_id: str
    version: str
    report_count: int
    samples: float
    window_sec: float
    errors: Optional[int]
    hist: Histogram
    usable: bool
    exclude_reasons: list[str] = field(default_factory=list)
    approx: bool = False
    ticks: list[int] = field(default_factory=list)


@dataclass
class CohortView:
    version: str
    hist: Histogram
    quantiles: dict[float, QuantilePoint]
    total_samples: float
    error_count: Optional[int]          # None = 错误指标缺失
    error_samples: float               # 携带错误计数的样本量
    instances: list[InstanceEvidence]
    usable_instances: int
    expected_instances: int
    expected_requests: float
    instance_coverage: float            # usable / expected（expected=0 时为 1.0 若有数据）
    traffic_coverage: float             # usable samples / expected_requests
    error_metric_complete: bool = True  # 队列内所有报告都带 errors 字段
    unassigned_samples: float = 0.0    # 无法归属版本的报告样本量（全局核算用）
    quality: str = "exact"              # exact | mixed | approx_only | insufficient
    warnings: list[str] = field(default_factory=list)
    tick_range: Optional[tuple[int, int]] = None

    def to_summary(self) -> dict:
        return {
            "version": self.version,
            "total_samples": int(self.total_samples),
            "error_count": self.error_count,
            "error_rate": (round(self.error_count / self.error_samples, 6)
                           if self.error_count is not None and self.error_samples > 0 else None),
            "error_metric_complete": self.error_metric_complete,
            "usable_instances": self.usable_instances,
            "expected_instances": self.expected_instances,
            "instance_coverage": round(self.instance_coverage, 4),
            "traffic_coverage": round(self.traffic_coverage, 4),
            "quality": self.quality,
            "quantiles": {str(q): qp.to_dict() for q, qp in self.quantiles.items()},
            "warnings": self.warnings,
        }


class Collector:
    def __init__(self, canonical_edges: Sequence[float] = CANON_EDGES):
        self.edges = tuple(canonical_edges)
        # 全部已接收报告（按到达顺序）
        self.reports: list[DistributionReport] = []
        # 索引：version -> reports；以及无法归属的报告
        self._by_version: dict[str, list[DistributionReport]] = {}
        self._unassigned: list[DistributionReport] = []
        # 钉存的基线快照
        self.pinned_baseline: Optional[CohortView] = None

    # ------------------------------------------------------------- ingestion
    def ingest(self, report: DistributionReport) -> list[str]:
        """接收一条报告；返回校验错误列表（空列表表示接受）。"""
        errs = report.validate()
        if errs:
            return errs
        self.reports.append(report)
        if report.version_assignable:
            self._by_version.setdefault(report.version, []).append(report)
        else:
            self._unassigned.append(report)
        return []

    def ingest_many(self, reports: Sequence[DistributionReport]) -> list[tuple[str, list[str]]]:
        out = []
        for r in reports:
            out.append((r.instance_id, self.ingest(r)))
        return out

    def versions(self) -> list[str]:
        return sorted(self._by_version.keys())

    def unassigned_reports(self) -> list[DistributionReport]:
        return list(self._unassigned)

    def reports_of(self, version: str, ticks: Optional[Sequence[int]] = None,
                   tick_lo: Optional[int] = None, tick_hi: Optional[int] = None) -> list[DistributionReport]:
        reps = self._by_version.get(version, [])
        out = []
        for r in reps:
            if ticks is not None and r.tick not in set(ticks):
                continue
            if tick_lo is not None and r.tick < tick_lo:
                continue
            if tick_hi is not None and r.tick > tick_hi:
                continue
            out.append(r)
        return out

    # ------------------------------------------------------------- cohort
    def build_cohort(
        self,
        version: str,
        *,
        ticks: Optional[Sequence[int]] = None,
        tick_lo: Optional[int] = None,
        tick_hi: Optional[int] = None,
        expected: Optional[ExpectedCohort] = None,
        min_instance_samples: int = 500,
        min_window_sec: float = 120.0,
        guard_qs: Sequence[float] = GUARD_QUANTILES,
    ) -> Optional[CohortView]:
        """构建某版本在选定 tick 窗口内的队列视图。

        每个实例的多条 tick 报告先归一化到规范网格并相加；随后按成熟度
        （样本量 + 窗口时长 + 分布可解析）决定是否计入门禁聚合。
        不可用实例的证据保留在 ``instances`` 中并给出原因，但**不计入**
        合并分布与覆盖分子——它不会被当成 0，而是形成覆盖缺口。
        """
        reps = self.reports_of(version, ticks=ticks, tick_lo=tick_lo, tick_hi=tick_hi)
        if not reps:
            return None

        expected_instances = expected.instances if expected else 0
        expected_requests = expected.expected_requests if expected else 0.0

        # 按实例分组
        by_inst: dict[str, list[DistributionReport]] = {}
        for r in reps:
            by_inst.setdefault(r.instance_id, []).append(r)

        evidences: list[InstanceEvidence] = []
        merged: Optional[Histogram] = None
        error_count_sum = 0
        error_samples = 0.0
        error_metric_complete = True
        total_samples = 0.0
        approx_usable = 0
        fine_usable = 0

        for inst_id, ireps in sorted(by_inst.items()):
            inst_hist: Optional[Histogram] = None
            inst_samples = 0.0
            inst_window = 0.0
            inst_errors = 0
            inst_error_samples = 0.0
            err_present = False
            approx = False
            inst_ticks: list[int] = []
            for r in sorted(ireps, key=lambda x: (x.tick, x.window_start)):
                h = r.to_histogram(self.edges)
                inst_hist = h if inst_hist is None else inst_hist.add_same_grid(h)
                s = r.total_requests if r.total_requests is not None else h.total()
                inst_samples += s
                inst_window += max(0.0, r.window_sec)
                inst_ticks.append(r.tick)
                if r.errors is not None:
                    inst_errors += r.errors
                    err_present = True
                    inst_error_samples += s
                else:
                    error_metric_complete = False
                if r.kind == "sketch" or (r.approx_eps is not None and r.approx_eps > 0.02) \
                        or (r.kind == "histogram" and not r.is_fine_histogram()):
                    approx = True

            reasons: list[str] = []
            usable = True
            if inst_samples < min_instance_samples:
                usable = False
                reasons.append(f"samples {int(inst_samples)} < min {min_instance_samples}")
            if inst_window < min_window_sec:
                usable = False
                reasons.append(f"window_sec {inst_window:.0f} < min {min_window_sec}")
            if inst_hist is None or inst_hist.total() <= 0:
                usable = False
                reasons.append("empty distribution")

            ev = InstanceEvidence(
                instance_id=inst_id, version=version, report_count=len(ireps),
                samples=inst_samples, window_sec=inst_window,
                errors=inst_errors if err_present else None,
                hist=inst_hist,  # type: ignore[arg-type]
                usable=usable, exclude_reasons=reasons, approx=approx,
                ticks=inst_ticks,
            )
            evidences.append(ev)

            if usable:
                total_samples += inst_samples
                if err_present:
                    error_count_sum += inst_errors
                    error_samples += inst_error_samples
                if approx:
                    approx_usable += 1
                else:
                    fine_usable += 1
                if merged is None:
                    merged = inst_hist
                else:
                    merged = merged.add_same_grid(inst_hist)

        if merged is None:
            # 有报告但全部不成熟：仍返回视图（用第一条实例 hist 载体），
            # 由 gate 依据 usable_instances=0 / 覆盖缺口判 HOLD。
            merged = evidences[0].hist

        qpoints = merged.quantiles(guard_qs) if merged.total() > 0 else {}

        usable_instances = sum(1 for e in evidences if e.usable)
        inst_cov = (usable_instances / expected_instances) if expected_instances > 0 else float(usable_instances > 0)
        traffic_cov = (total_samples / expected_requests) if expected_requests > 0 else float(
            total_samples > 0
        )

        if usable_instances == 0:
            quality = "insufficient"
        elif approx_usable > 0 and fine_usable > 0:
            quality = "mixed"          # 同一队列里精确与近似证据并存
        elif approx_usable > 0:
            quality = "approx_only"
        else:
            quality = "exact"

        warnings: list[str] = []
        for e in evidences:
            if not e.usable:
                warnings.append(
                    f"instance {e.instance_id}({version}) excluded: " + "; ".join(e.exclude_reasons)
                )
        unassigned_samples = sum(
            (r.total_requests if r.total_requests is not None else
             (r.to_histogram(self.edges).total() if r.kind == "histogram" else 0.0))
            for r in self._unassigned
        )

        tr = None
        if ticks is not None and ticks:
            tr = (min(ticks), max(ticks))
        elif tick_lo is not None or tick_hi is not None:
            tr = (tick_lo if tick_lo is not None else 0, tick_hi if tick_hi is not None else 0)

        return CohortView(
            version=version,
            hist=merged,
            quantiles=qpoints,
            total_samples=total_samples,
            error_count=error_count_sum if error_samples > 0 else None,
            error_samples=error_samples,
            error_metric_complete=error_metric_complete,
            instances=evidences,
            usable_instances=usable_instances,
            expected_instances=expected_instances,
            expected_requests=expected_requests,
            instance_coverage=min(1.0, inst_cov) if expected_instances > 0 else inst_cov,
            traffic_coverage=min(1.0, traffic_cov) if expected_requests > 0 else traffic_cov,
            unassigned_samples=unassigned_samples,
            quality=quality,
            warnings=warnings,
            tick_range=tr,
        )

    # ------------------------------------------------------------- baseline
    def pin_baseline(self, view: CohortView) -> CohortView:
        """深拷贝并钉存一个基线队列快照（切换后旧版本消失时用于对比）。"""
        self.pinned_baseline = copy.deepcopy(view)
        return self.pinned_baseline

    def get_pinned_baseline(self) -> Optional[CohortView]:
        return self.pinned_baseline
