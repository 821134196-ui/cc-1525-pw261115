"""可合并的延迟分布原语。

核心原则
--------
* 分位数**不可加**：跨实例聚合必须合并分布数据（直方图计数 / 草图重建），
  绝不能把各实例的 p50/p99 直接平均。
* 所有聚合都在统一的规范对数桶网格上进行；不同分辨率的报告通过显式的
  「桶内对数均匀质量再分配」重分箱到规范网格，并携带分辨率不确定性
  （``r``），近似数据不会被伪装成精确数据。
* 缺失就是缺失：没有报告的实例不产生任何计数，覆盖量由采集器单独核算，
  本模块不提供任何「缺失补 0」路径。

仅依赖 Python 标准库。延迟单位统一为毫秒(ms)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

# ---------------------------------------------------------------------------
# 规范网格：1ms .. 1_000_000ms(1000s)，100 个对数等宽桶，相邻边界比约 1.15。
# 覆盖合成场景里的全部延迟（正常 ~10-300ms，尖峰 ~1s-30s）。
# ---------------------------------------------------------------------------
CANON_EDGES: tuple[float, ...] = tuple(
    1.0 * (1_000_000.0 / 1.0) ** (i / 100.0) for i in range(101)
)

# 细粒度直方图判定：相邻桶边界最大比值 <= 该值时视为精确直方图证据。
FINE_GRID_MAX_RATIO = 1.25
# 桶内对数线性插值的模型误差系数（保守取桶半对数宽的 0.3）。
INTERP_ERROR_KAPPA = 0.30

GUARD_QUANTILES: tuple[float, ...] = (0.50, 0.95, 0.99, 0.999)


def log_edges(lo: float, hi: float, n_bins: int) -> tuple[float, ...]:
    """生成 ``n_bins+1`` 个对数等距边界。"""
    if lo <= 0 or hi <= lo or n_bins < 1:
        raise ValueError(f"bad log edges: lo={lo} hi={hi} n={n_bins}")
    ratio = hi / lo
    return tuple(lo * ratio ** (i / n_bins) for i in range(n_bins + 1))


def grid_max_ratio(edges: Sequence[float]) -> float:
    return max(edges[i + 1] / edges[i] for i in range(len(edges) - 1))


def normal_cdf(z: float) -> float:
    """标准正态 CDF（math.erf 实现）。"""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_ppf(p: float, tol: float = 1e-12) -> float:
    """标准正态分位数（对 erf CDF 做二分反演，精度足够标定用）。"""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    lo, hi = -12.0, 12.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


@dataclass
class QuantilePoint:
    """单个分位点的估计与不确定性。

    ``value``       对数线性插值点估计(ms)
    ``se_log``      对数尺度上的渐近抽样标准误
    ``r_log``       分辨率/近似系统误差 allowance（对数尺度，保守）
    ``lo_bucket``/``hi_bucket``  落点桶的硬边界（区间删失信息）
    ``censored``    分位是否落入无上界的溢出桶
    """

    q: float
    value: float
    se_log: float
    r_log: float
    lo_bucket: float
    hi_bucket: float
    censored: bool = False

    def log_lo(self, z: float = 1.96) -> float:
        """保守下界（对数尺度：抽样 CI 与分辨率 allowance 相加）。"""
        return math.log(self.value) - z * self.se_log - self.r_log

    def log_hi(self, z: float = 1.96) -> float:
        return math.log(self.value) + z * self.se_log + self.r_log

    def lo(self, z: float = 1.96) -> float:
        return math.exp(self.log_lo(z))

    def hi(self, z: float = 1.96) -> float:
        if self.censored or math.isinf(self.hi_bucket):
            return math.inf
        return math.exp(self.log_hi(z))

    def to_dict(self) -> dict:
        return {
            "q": self.q,
            "value_ms": round(self.value, 4),
            "lo_ms": None if math.isinf(self.lo()) else round(self.lo(), 4),
            "hi_ms": None if math.isinf(self.hi()) else round(self.hi(), 4),
            "se_log": round(self.se_log, 5),
            "r_log": round(self.r_log, 5),
            "censored": self.censored,
        }


@dataclass
class Histogram:
    """桶计数直方图。

    ``edges`` 长度 B+1 的有限递增边界；``counts[i]`` 为 ``[edges[i], edges[i+1])``
    内的观测数；``below`` 为 ``< edges[0]``；``above`` 为 ``>= edges[-1]``。
    ``r_bucket`` 为每个有限桶携带的分辨率 allowance（对数尺度），用于把
    粗粒度/近似来源的不确定性传播到合并结果。
    """

    edges: tuple[float, ...]
    counts: list[float]
    below: float = 0.0
    above: float = 0.0
    r_bucket: Optional[list[float]] = None
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.edges) < 2:
            raise ValueError("histogram needs at least 2 edges")
        if len(self.counts) != len(self.edges) - 1:
            raise ValueError("counts length must be len(edges)-1")
        if self.r_bucket is None:
            self.r_bucket = [self._default_r(i) for i in range(len(self.counts))]
        elif len(self.r_bucket) != len(self.counts):
            raise ValueError("r_bucket length mismatch")

    def _default_r(self, i: int) -> float:
        lo, hi = self.edges[i], self.edges[i + 1]
        if lo <= 0:
            return INTERP_ERROR_KAPPA * 0.5 * math.log(max(hi, 1e-9) / 1e-9)
        return INTERP_ERROR_KAPPA * 0.5 * math.log(hi / lo)

    def total(self) -> float:
        return float(self.below + self.above + sum(self.counts))

    def is_fine(self, max_ratio: float = FINE_GRID_MAX_RATIO) -> bool:
        return grid_max_ratio(self.edges) <= max_ratio

    # ------------------------------------------------------------------ merge
    def add_same_grid(self, other: "Histogram") -> "Histogram":
        """合并同网格直方图：计数逐桶相加（这才是正确的分布合并）。

        分辨率不确定性 ``r`` 按桶内质量做 RMS 传播（独立证据的标准不确定度
        合成），而不是对分位点做任何平均。
        """
        if self.edges != other.edges:
            raise ValueError("add_same_grid requires identical edges; use rebin_to")
        counts = [a + b for a, b in zip(self.counts, other.counts)]
        r_self = self.r_bucket or [self._default_r(i) for i in range(len(self.counts))]
        r_other = other.r_bucket or [other._default_r(i) for i in range(len(other.counts))]
        r: list[float] = []
        for i, c in enumerate(counts):
            if c > 0:
                r.append(math.sqrt(
                    (r_self[i] ** 2 * self.counts[i] + r_other[i] ** 2 * other.counts[i]) / c
                ))
            else:
                r.append(max(r_self[i], r_other[i]))
        return Histogram(
            edges=self.edges,
            counts=counts,
            below=self.below + other.below,
            above=self.above + other.above,
            r_bucket=r,
            label=self.label,
        )

    def rebin_to(
        self,
        target_edges: Sequence[float],
        r_override: Optional[float] = None,
    ) -> "Histogram":
        """把本直方图按「桶内对数均匀」假设重分箱到 ``target_edges``。

        这是一个**显式标注的近似**：粗桶内质量按对数尺度均匀摊到目标桶，
        同时按摊入质量加权传播源桶的分辨率不确定度（RMS），因此下游能知道
        哪些尾部位置的证据来自粗分布、占比多大。
        """
        te = tuple(float(x) for x in target_edges)
        nb = len(te) - 1
        out_counts = [0.0] * nb
        r2_acc = [0.0] * nb

        def absorb(j: int, mass: float, r: float) -> None:
            if mass <= 0:
                return
            out_counts[j] += mass
            r2_acc[j] += mass * r * r

        def add_mass_log(lo: float, hi: float, mass: float, r: float) -> None:
            """把区间 [lo, hi)（均为正）的质量按对数长度分到目标桶。"""
            if mass <= 0:
                return
            l_lo, l_hi = math.log(lo), math.log(hi)
            span = l_hi - l_lo
            if span <= 0:
                return
            for j in range(nb):
                ov_lo = max(l_lo, math.log(te[j]))
                ov_hi = min(l_hi, math.log(te[j + 1]))
                if ov_hi > ov_lo:
                    absorb(j, mass * (ov_hi - ov_lo) / span, r)

        out_below = 0.0
        out_above = 0.0

        # below 区 [0, edges[0])：在原始尺度均匀分摊到与 [0, e0) 相交的目标桶
        if self.below > 0:
            e0 = self.edges[0]
            r_below = r_override if r_override is not None else 0.2
            for j in range(nb):
                tlo, thi = te[j], te[j + 1]
                ov = max(0.0, min(thi, e0) - max(tlo, 0.0))
                if ov > 0:
                    absorb(j, self.below * ov / e0, r_below)
        # 有限桶
        for i, m in enumerate(self.counts):
            if m <= 0:
                continue
            r = self.r_bucket[i] if self.r_bucket else self._default_r(i)
            if r_override is not None:
                r = max(r, r_override)
            add_mass_log(self.edges[i], self.edges[i + 1], float(m), r)
        # above 区 [edges[-1], inf)：不伪造远端形状，全部计入目标 above
        if self.above > 0:
            out_above += self.above

        out_r = [
            math.sqrt(r2_acc[j] / out_counts[j]) if out_counts[j] > 0 else 0.0
            for j in range(nb)
        ]
        return Histogram(
            edges=te, counts=out_counts, below=out_below, above=out_above,
            r_bucket=out_r, label=self.label + "->rebin",
        )

    # -------------------------------------------------------------- quantiles
    def _regions(self) -> list[tuple[str, float, float, float, float]]:
        """返回有序区域: (name, lo, hi, mass, r_log)。"""
        regs: list[tuple[str, float, float, float, float]] = []
        if self.below > 0:
            regs.append(("below", 0.0, self.edges[0], float(self.below), 0.2))
        for i, m in enumerate(self.counts):
            if m > 0:
                r = self.r_bucket[i] if self.r_bucket else self._default_r(i)
                regs.append(("bin", self.edges[i], self.edges[i + 1], float(m), r))
        if self.above > 0:
            regs.append(("above", self.edges[-1], math.inf, float(self.above), 0.5))
        return regs

    def quantile(self, q: float, z: float = 1.96) -> QuantilePoint:
        if not 0 < q < 1:
            raise ValueError(f"quantile q must be in (0,1), got {q}")
        n = self.total()
        if n <= 0:
            raise ValueError("cannot compute quantile of empty histogram (missing data, not zero)")
        target = q * n
        cum = 0.0
        regions = self._regions()
        for name, lo, hi, mass, r in regions:
            if target <= cum + mass:
                f = 0.0 if mass <= 0 else min(1.0, max(0.0, (target - cum) / mass))
                if name == "above":
                    # 右删失：点估计退化为下界，标记 censored
                    return QuantilePoint(q, value=lo, se_log=0.0, r_log=r,
                                         lo_bucket=lo, hi_bucket=math.inf, censored=True)
                if name == "below" or lo <= 0:
                    value = max(1e-9, f * hi)  # 原始尺度线性
                    y = math.log(max(value, 1e-9))
                    g_y = mass / n / max(math.log(hi / max(lo, 1e-9)) if lo > 0 else 1.0, 1e-9)
                else:
                    y_lo, y_hi = math.log(lo), math.log(hi)
                    y = y_lo + f * (y_hi - y_lo)  # 桶内对数线性插值
                    value = math.exp(y)
                    g_y = mass / n / max(y_hi - y_lo, 1e-12)
                se_log = math.sqrt(q * (1 - q) / n) / max(g_y, 1e-12)
                return QuantilePoint(
                    q=q, value=value, se_log=min(se_log, 1.0), r_log=r,
                    lo_bucket=lo, hi_bucket=hi, censored=False,
                )
            cum += mass
        # 浮点兜底：目标越过所有累计边界（极少见），按最后一个非空桶上沿估计
        name, lo, hi, mass, r = regions[-1]
        if name == "above" or math.isinf(hi):
            return QuantilePoint(q, value=lo, se_log=0.05, r_log=r,
                                 lo_bucket=lo, hi_bucket=math.inf, censored=True)
        value = hi
        return QuantilePoint(q, value=value, se_log=0.05, r_log=r,
                             lo_bucket=lo, hi_bucket=hi, censored=False)

    def quantiles(self, qs: Sequence[float] = GUARD_QUANTILES, z: float = 1.96) -> dict[float, QuantilePoint]:
        return {q: self.quantile(q, z=z) for q in qs}


# ---------------------------------------------------------------------------
# 已知真实分布：对数正态混合（合成流量的 ground truth，可精确求分位）
# ---------------------------------------------------------------------------
@dataclass
class LognormalMixture:
    """``components = [(weight, mu, sigma), ...]``，X = exp(N(mu, sigma^2))，单位 ms。"""

    components: list[tuple[float, float, float]]

    def __post_init__(self) -> None:
        wsum = sum(w for w, _, _ in self.components)
        if abs(wsum - 1.0) > 1e-6:
            self.components = [(w / wsum, m, s) for w, m, s in self.components]

    def sample(self, rng) -> float:
        u = rng.random()
        acc = 0.0
        for w, mu, sigma in self.components:
            acc += w
            if u <= acc:
                return math.exp(rng.gauss(mu, sigma))
        w, mu, sigma = self.components[-1]
        return math.exp(rng.gauss(mu, sigma))

    def cdf(self, x: float) -> float:
        if x <= 0:
            return 0.0
        lx = math.log(x)
        return sum(w * normal_cdf((lx - mu) / sigma) for w, mu, sigma in self.components)

    def pdf_log_density_y(self, y: float) -> float:
        """Y=ln X 的密度 g(y)，用于分位标准误标定。"""
        total = 0.0
        for w, mu, sigma in self.components:
            z = (y - mu) / sigma
            total += w * math.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))
        return total

    def quantile(self, q: float, lo: float = 1e-4, hi: float = 1.0e8, tol: float = 1e-10) -> float:
        if q <= 0:
            return 0.0
        if q >= 1:
            return math.inf
        for _ in range(120):
            mid = math.sqrt(lo * hi) if lo > 0 else (lo + hi) / 2  # 对数二分
            if self.cdf(mid) < q:
                lo = mid
            else:
                hi = mid
            if math.log(hi / lo) < tol:
                break
        return math.sqrt(lo * hi)

    def quantiles(self, qs: Sequence[float]) -> dict[float, float]:
        return {q: self.quantile(q) for q in qs}


def pooled_truth(segments: Sequence[tuple[float, LognormalMixture]]) -> LognormalMixture:
    """把多个实例/时间段的真实混合按期望样本量加权成队列真实分布。

    ``segments`` 每项为 ``(expected_sample_count, mixture)``；加权后得到
    该队列在该窗口内的**真实**分布（用于验证合并估计是否逼近真值）。
    """
    total_w = sum(w for w, _ in segments)
    comps: list[tuple[float, float, float]] = []
    for weight, mix in segments:
        for w, mu, sigma in mix.components:
            comps.append((weight * w / total_w, mu, sigma))
    return LognormalMixture(comps)


def naive_average_quantiles(per_instance_q: dict[str, dict[float, float]]) -> dict[float, float]:
    """**错误示范**：把各实例分位点直接算术平均。

    仅用于验证对照与报告中的反例；生产聚合路径禁止调用。
    分位数不是可加量，等权平均还会让「少数高峰实例」被多数正常实例稀释，
    或在流量不均时彻底偏离池化分布。
    """
    qs = next(iter(per_instance_q.values())).keys()
    out: dict[float, float] = {}
    for q in qs:
        vals = [qd[q] for qd in per_instance_q.values() if q in qd]
        out[q] = sum(vals) / len(vals) if vals else math.nan
    return out
