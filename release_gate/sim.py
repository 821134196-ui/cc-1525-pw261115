"""合成流量生成器与已知真实分布。

所有延迟都由 :class:`LognormalMixture` 生成（对数正态混合），其 CDF/分位
可由 erf/二分精确求逆 —— 因此采集器/门禁的估计可以和**已知真值**直接对照。

内置题目要求的全部病理形态：

* ``peaky`` 角色：少数实例携带低频极重尾尖峰（少数实例有高峰）；
* ``kind="coarse"|"sketch"``：实例只上报粗桶直方图或近似分位草图；
* 升级/重启 tick 只产生 20s 短窗口报告（重启后短窗口）；
* ``missing_ticks``：实例完全不上报（缺失，不是 0）；
* ``blips``：单 tick 急性尖峰（用于权衡实验）；
* 版本标签随滚动发布变化，采集器按版本分队列。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .dist import CANON_EDGES, LognormalMixture
from .reports import DistributionReport

TICK_SEC = 60.0
SHORT_WINDOW_SEC = 20.0
HARM_SLO_MS = 500.0          # 用户侧延迟 SLO：超过即计为一次受影响请求
COARSE_EDGES: tuple[float, ...] = (
    1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0,
)
SKETCH_QS = (0.50, 0.90, 0.95, 0.99, 0.999)

V1 = "v1.0.0"
V2 = "v2.1.0"


# ---------------------------------------------------------------------------
# 已知真实分布库（参数固定，便于复现与对照）
# ---------------------------------------------------------------------------
def normal_latency(mu_shift: float = 0.0, sigma: float = 0.38) -> LognormalMixture:
    """普通实例：对数正态，中位 ~42ms（mu=ln42≈3.74）。"""
    return LognormalMixture([(1.0, math.log(42.0) + mu_shift, sigma)])


def peaky_latency(spike_weight: float = 0.008, spike_mu: float = math.log(6500.0),
                   spike_sigma: float = 0.85, base_shift: float = 0.0) -> LognormalMixture:
    """高峰实例：99.2% 普通延迟 + 0.8% 秒级尖峰（可加重为回归形态）。"""
    return LognormalMixture([
        (1.0 - spike_weight, math.log(45.0) + base_shift, 0.40),
        (spike_weight, spike_mu, spike_sigma),
    ])


def severe_regression() -> LognormalMixture:
    """快速严重回归：整体右移 ~3×（mu+1.1）且尾部更散。"""
    return normal_latency(mu_shift=1.10, sigma=0.42)


def severe_blip() -> LognormalMixture:
    """单 tick 全量急性停滞：中位 ~13s。"""
    return LognormalMixture([(1.0, math.log(13000.0), 0.55)])


def error_storm_mixture() -> LognormalMixture:
    return normal_latency()


def shift_mixture(mix: LognormalMixture, dmu: float = 0.0,
                  dsigma: float = 0.0) -> LognormalMixture:
    """对混合分布所有对数分量整体平移/调散（用于构造版本回归形态）。"""
    return LognormalMixture([
        (w, mu + dmu, max(0.05, sigma + dsigma)) for w, mu, sigma in mix.components
    ])


@dataclass
class InstanceSpec:
    id: str
    rate: float = 4000.0                 # 每个 60s tick 的期望请求数
    kind: str = "fine"                    # fine | coarse | sketch
    base: LognormalMixture = field(default_factory=normal_latency)
    candidate: Optional[LognormalMixture] = None  # None => 新版本与基线同分布
    err_v1: float = 0.001
    err_v2: float = 0.001
    missing_ticks: set[int] = field(default_factory=set)
    blips: dict[int, LognormalMixture] = field(default_factory=dict)
    seed: int = 1234

    def dist_for(self, version: str, tick: int) -> LognormalMixture:
        if tick in self.blips:
            return self.blips[tick]
        if version == V2 and self.candidate is not None:
            return self.candidate
        return self.base

    def error_rate_for(self, version: str) -> float:
        return self.err_v2 if version == V2 else self.err_v1


@dataclass
class TruthSegment:
    instance_id: str
    version: str
    tick: int
    weight: float
    mixture: LognormalMixture


@dataclass
class TickResult:
    tick: int
    reports: list[DistributionReport]
    missing_instances: list[str]
    truth_segments: list[TruthSegment]
    harm_requests: int
    error_requests: int
    harm_by_version: dict[str, int] = field(default_factory=dict)
    errors_by_version: dict[str, int] = field(default_factory=dict)


def make_fleet(
    *,
    n: int = 10,
    peaky_ids: tuple[str, ...] = ("i2", "i7"),
    kind: str = "fine",
    rates: Optional[dict[str, float]] = None,
    candidate_factory=None,
    err_v2: float = 0.001,
    missing: Optional[dict[str, set[int]]] = None,
    blips: Optional[dict[str, dict[int, LognormalMixture]]] = None,
    seed: int = 20261208,
) -> list[InstanceSpec]:
    """构造标准 10 实例舰队：8 普通 + 2 高峰，流量可有差异。"""
    specs: list[InstanceSpec] = []
    for i in range(n):
        iid = f"i{i}"
        is_peaky = iid in peaky_ids
        rate = (rates or {}).get(iid, 4000.0 * (1.6 if is_peaky else 1.0))
        # 高峰实例流量略大（少数实例承担更高负载）
        base = peaky_latency() if is_peaky else normal_latency()
        cand = candidate_factory(iid, is_peaky) if candidate_factory else None
        specs.append(InstanceSpec(
            id=iid, rate=rate, kind=kind, base=base, candidate=cand,
            err_v2=err_v2,
            missing_ticks=set((missing or {}).get(iid, ())),
            blips=dict((blips or {}).get(iid, {})),
            seed=seed + i * 7919,
        ))
    return specs


def bin_samples(samples: list[float], edges: tuple[float, ...]) -> tuple[list[float], float, float]:
    counts = [0.0] * (len(edges) - 1)
    below = above = 0.0
    for x in samples:
        if x < edges[0]:
            below += 1
        elif x >= edges[-1]:
            above += 1
        else:
            # bisect_right-1：edges 严格递增
            lo, hi = 0, len(edges) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if edges[mid] <= x:
                    lo = mid
                else:
                    hi = mid
            counts[lo] += 1
    return counts, below, above


class Simulation:
    """逐 tick 驱动的合成环境；控制器通过 :meth:`upgrade` 改变版本分布。"""

    def __init__(self, specs: list[InstanceSpec], tick_sec: float = TICK_SEC,
                 harm_slo_ms: float = HARM_SLO_MS):
        self.specs = {s.id: s for s in specs}
        self.order = [s.id for s in specs]
        self.tick_sec = tick_sec
        self.harm_slo_ms = harm_slo_ms
        self.rngs = {sid: random.Random(spec.seed) for sid, spec in self.specs.items()}
        self.versions: dict[str, str] = {sid: V1 for sid in self.order}
        # 动态重启事件：instance -> 发生短窗口的 tick
        self.restart_at: dict[str, int] = {}

    def set_version(self, instance_id: str, version: str, restart_tick: Optional[int] = None) -> None:
        self.versions[instance_id] = version
        if restart_tick is not None:
            self.restart_at[instance_id] = restart_tick

    def schedule_restart(self, instance_id: str, tick: int) -> None:
        self.restart_at[instance_id] = tick

    def step(self, tick: int) -> TickResult:
        reports: list[DistributionReport] = []
        missing: list[str] = []
        segments: list[TruthSegment] = []
        harm = 0
        errors_total = 0
        harm_by_version: dict[str, int] = {V1: 0, V2: 0}
        errors_by_version: dict[str, int] = {V1: 0, V2: 0}

        for iid in self.order:
            spec = self.specs[iid]
            rng = self.rngs[iid]
            version = self.versions[iid]

            if tick in spec.missing_ticks:
                missing.append(iid)
                continue

            is_restart = self.restart_at.get(iid) == tick
            window_sec = SHORT_WINDOW_SEC if is_restart else self.tick_sec
            frac = window_sec / self.tick_sec
            jitter = 0.92 + 0.16 * rng.random()
            n = max(1, int(round(spec.rate * frac * jitter)))

            mix = spec.dist_for(version, tick)
            err_rate = spec.error_rate_for(version)
            samples = [mix.sample(rng) for _ in range(n)]
            errs = sum(1 for _ in range(n) if rng.random() < err_rate)
            lat_harm = sum(1 for x in samples if x > self.harm_slo_ms)
            errors_total += errs
            harm += lat_harm + errs
            harm_by_version[version] = harm_by_version.get(version, 0) + lat_harm + errs
            errors_by_version[version] = errors_by_version.get(version, 0) + errs

            segments.append(TruthSegment(iid, version, tick, float(n), mix))

            w_start = tick * self.tick_sec
            w_end = w_start + window_sec
            base_kwargs = dict(
                instance_id=iid, version=version, tick=tick,
                window_start=w_start, window_end=w_end, window_sec=window_sec,
                errors=errs, total_requests=n,
                uptime_sec=window_sec if is_restart else None,
            )

            if spec.kind == "fine":
                counts, below, above = bin_samples(samples, CANON_EDGES)
                reports.append(DistributionReport(
                    kind="histogram", edges=CANON_EDGES, counts=counts,
                    below=below, above=above, approx_eps=0.0,
                    note="restart-short-window" if is_restart else "fine-histogram",
                    **base_kwargs,
                ))
            elif spec.kind == "coarse":
                counts, below, above = bin_samples(samples, COARSE_EDGES)
                reports.append(DistributionReport(
                    kind="histogram", edges=COARSE_EDGES, counts=counts,
                    below=below, above=above,
                    note=("restart-short-window+coarse" if is_restart
                          else "coarse-approx-distribution"),
                    **base_kwargs,
                ))
            elif spec.kind == "sketch":
                ordered = sorted(samples)
                anchors: dict[float, float] = {}
                eps = 0.03
                for q in SKETCH_QS:
                    idx = min(n - 1, max(0, int(q * n)))
                    emp = ordered[idx]
                    # 草图近似误差：有界乘性扰动（误差界 eps）
                    pert = 1.0 + eps * (rng.random() * 2.0 - 1.0)
                    anchors[q] = emp * pert
                reports.append(DistributionReport(
                    kind="sketch", sketch_quantiles=anchors, sketch_eps=eps,
                    note=("restart-short-window+sketch" if is_restart
                          else "approx-quantile-sketch"),
                    **base_kwargs,
                ))
            else:
                raise ValueError(f"unknown kind {spec.kind}")

        return TickResult(
            tick=tick, reports=reports, missing_instances=missing,
            truth_segments=segments, harm_requests=harm, error_requests=errors_total,
            harm_by_version=harm_by_version, errors_by_version=errors_by_version,
        )
