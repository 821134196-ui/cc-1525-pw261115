"""指标上报报告模型。

每个实例在一个观测窗口内上报一条 :class:`DistributionReport`：

* 必须带 ``instance_id`` 与 ``version``（切换期新旧版本靠它分队列，
  缺失/未知版本会被隔离，绝不并入任一版本）。
* 分布证据有两种形态：
  - ``kind="histogram"``：桶边界 + 桶计数（可以是规范细网格，也可以是
    实例侧的粗网格——后者带更大的分辨率不确定性）；
  - ``kind="sketch"``：近似分位锚点 + 草图误差界 ``sketch_eps``
    （例如 t-digest / DDSketch 类近似分布）。
* ``errors`` 为错误请求数；``None`` 表示该实例根本没有上报错误指标
  （与 ``0`` 次错误严格区分：缺失不是零）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from .dist import (
    CANON_EDGES,
    FINE_GRID_MAX_RATIO,
    Histogram,
    grid_max_ratio,
    log_edges,
)

SCHEMA = "release-gate/latency-report-v1"


@dataclass
class DistributionReport:
    instance_id: str
    version: str                       # 例如 "v2.3.0"；"" / "unknown" 视为无法归属
    tick: int                          # 虚拟时钟 tick（真实部署可用时间戳）
    window_start: float                # 窗口起点（秒，虚拟时钟）
    window_end: float                  # 窗口终点
    window_sec: float                  # 窗口长度（= end-start，重启后可能很短）
    kind: str = "histogram"            # "histogram" | "sketch"
    # histogram 字段
    edges: Optional[tuple[float, ...]] = None
    counts: Optional[Sequence[float]] = None
    below: float = 0.0
    above: float = 0.0
    approx_eps: Optional[float] = None  # 显式近似误差界（对数相对）；粗网格可留空由几何推导
    # sketch 字段：{q: value_ms} 锚点
    sketch_quantiles: Optional[dict[float, float]] = None
    sketch_eps: float = 0.03
    # 通用
    errors: Optional[int] = 0          # None = 错误指标缺失
    total_requests: Optional[int] = None
    uptime_sec: Optional[float] = None
    traffic_weight: Optional[float] = None  # 可选：负载均衡侧流量份额
    schema: str = SCHEMA
    note: str = ""

    # ----------------------------------------------------------- validation
    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.instance_id:
            errs.append("missing instance_id")
        if self.window_sec <= 0:
            errs.append(f"bad window_sec={self.window_sec}")
        if self.kind == "histogram":
            if not self.edges or self.counts is None:
                errs.append("histogram report requires edges and counts")
            else:
                if len(self.counts) != len(self.edges) - 1:
                    errs.append(
                        f"counts len {len(self.counts)} != edges-1 {len(self.edges) - 1}"
                    )
                if any(e <= 0 for e in self.edges):
                    errs.append("edges must be positive")
                if any(self.edges[i + 1] <= self.edges[i] for i in range(len(self.edges) - 1)):
                    errs.append("edges must be strictly increasing")
                if any(c < 0 for c in self.counts):
                    errs.append("counts must be non-negative")
        elif self.kind == "sketch":
            if not self.sketch_quantiles:
                errs.append("sketch report requires sketch_quantiles anchors")
            else:
                qs = sorted(self.sketch_quantiles)
                if any(not 0 < q < 1 for q in qs):
                    errs.append("sketch quantile keys must be in (0,1)")
                vals = [self.sketch_quantiles[q] for q in qs]
                if any(v <= 0 for v in vals):
                    errs.append("sketch quantile values must be positive latency ms")
                if any(vals[i + 1] < vals[i] for i in range(len(vals) - 1)):
                    errs.append("sketch quantile values must be non-decreasing")
                if not (0.0 <= self.sketch_eps < 1.0):
                    errs.append("sketch_eps out of range")
        else:
            errs.append(f"unknown kind={self.kind!r}")
        if self.errors is not None and self.errors < 0:
            errs.append("errors must be non-negative or None")
        return errs

    @property
    def version_assignable(self) -> bool:
        return bool(self.version) and self.version not in ("unknown", "unassigned")

    def distribution_total(self) -> float:
        if self.kind == "histogram":
            return float(self.below + self.above + sum(self.counts or []))
        if self.total_requests is not None:
            return float(self.total_requests)
        # sketch：用最大锚点 q 之上的尾部与锚点间隔估算总样本不可靠；
        # 仿真器总是显式给 total_requests。
        raise ValueError("sketch report needs total_requests")

    def grid_ratio(self) -> Optional[float]:
        if self.kind == "histogram" and self.edges:
            return grid_max_ratio(self.edges)
        return None

    def is_fine_histogram(self) -> bool:
        return (
            self.kind == "histogram"
            and self.edges is not None
            and grid_max_ratio(self.edges) <= FINE_GRID_MAX_RATIO
            and (self.approx_eps or 0.0) <= 0.02
        )

    def quality_r(self, q: float) -> float:
        """该报告在分位 q 处的分辨率/近似 allowance（对数尺度）。"""
        if self.kind == "sketch":
            return max(self.sketch_eps, 0.01)
        if self.approx_eps is not None:
            return float(self.approx_eps)
        if self.edges and self.counts:
            # 找 q 对应落点桶（按累计计数近似定位），返回该桶几何误差系数
            n = self.distribution_total()
            target = q * n
            cum = self.below
            for i, c in enumerate(self.counts):
                if target <= cum + c:
                    lo, hi = self.edges[i], self.edges[i + 1]
                    return 0.30 * 0.5 * math.log(hi / lo)
                cum += c
            return 0.5
        return 0.2

    # ------------------------------------------------------------- conversion
    def to_histogram(self, target_edges: Sequence[float] = CANON_EDGES) -> Histogram:
        """把任意报告归一化为目标网格上的 :class:`Histogram`。

        histogram 报告直接重分箱；sketch 报告先用锚点构造分段质量区间，
        再按对数均匀摊到目标网格（近似路径，``r`` 携带草图误差界）。
        """
        errs = self.validate()
        if errs:
            raise ValueError(f"invalid report {self.instance_id}/{self.version}: {errs}")

        if self.kind == "histogram":
            src = Histogram(
                edges=tuple(self.edges),  # type: ignore[arg-type]
                counts=[float(c) for c in self.counts],  # type: ignore[arg-type]
                below=float(self.below),
                above=float(self.above),
                label=f"{self.instance_id}:{self.version}:t{self.tick}",
            )
            r_override = self.approx_eps
            if r_override is None and not src.is_fine():
                # 粗网格（如相邻边界比 4×）重分箱时，「桶内对数均匀」模型
                # 可能严重偏离真实分布；把源桶半对数宽作为分辨率 allowance
                # 下限传播，使下游区间足够宽 → 粗证据只能 HOLD/升级，
                # 不能对小差异产出确认性 BLOCK（大回归仍可确认）。
                r_override = 0.5 * math.log(grid_max_ratio(self.edges))
            rebinned = src.rebin_to(target_edges, r_override=r_override)
            return rebinned

        # ---- sketch -> 分段直方图 -----------------------------------------
        assert self.sketch_quantiles is not None
        anchors = sorted(self.sketch_quantiles.items())  # [(q, v_ms)]
        n = float(self.total_requests or 0)
        if n <= 0:
            raise ValueError("sketch report requires positive total_requests")
        te = tuple(float(x) for x in target_edges)
        h = Histogram(edges=te, counts=[0.0] * (len(te) - 1), below=0.0, above=0.0,
                      r_bucket=[max(self.sketch_eps, 0.01)] * (len(te) - 1),
                      label=f"{self.instance_id}:sketch")

        def spread(lo: float, hi: float, mass: float, r: float) -> None:
            """把质量按对数长度摊入目标网格；区间超出网格的部分计入 below/above。"""
            if mass <= 0 or hi <= lo:
                return
            l_lo, l_hi = math.log(max(lo, te[0])), math.log(min(hi, te[-1]))
            if l_hi <= l_lo:
                if hi < te[0]:
                    h.below += mass
                else:
                    h.above += mass
                return
            src_span = math.log(hi / max(lo, 1e-9))
            for j in range(len(te) - 1):
                ov_lo = max(l_lo, math.log(te[j]))
                ov_hi = min(l_hi, math.log(te[j + 1]))
                if ov_hi > ov_lo:
                    added = mass * (ov_hi - ov_lo) / src_span
                    h.counts[j] += added
                    h.r_bucket[j] = max(h.r_bucket[j] or 0.0, r)  # type: ignore[union-attr]
            # 源区间落在目标网格之外的质量（极端尾部）
            grid_lo, grid_hi = math.log(te[0]), math.log(te[-1])
            if math.log(max(lo, 1e-9)) < grid_lo and lo < te[0]:
                h.below += mass * (grid_lo - math.log(max(lo, 1e-9))) / src_span
            if math.log(hi) > grid_hi and hi > te[-1]:
                h.above += mass * (math.log(hi) - grid_hi) / src_span

        q0, v0 = anchors[0]
        # 首锚点以下的质量：在 [网格下界, v0] 内按对数均匀建模（q0 通常为 0.5）
        spread(te[0], max(v0, te[0] * 1.0001), n * q0, max(self.sketch_eps, 0.02))
        for (q_a, v_a), (q_b, v_b) in zip(anchors, anchors[1:]):
            mass = n * (q_b - q_a)
            spread(v_a, max(v_b, v_a * 1.0001), mass, max(self.sketch_eps, 0.01))
        q_last, v_last = anchors[-1]
        # 末锚点以上的尾部质量：摊到 [v_last, 网格上界]（不伪造更远形状）
        spread(max(v_last, te[0]), te[-1], n * (1.0 - q_last),
               max(self.sketch_eps, 0.05))
        return h

    # ---------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "instance_id": self.instance_id,
            "version": self.version,
            "tick": self.tick,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "window_sec": self.window_sec,
            "kind": self.kind,
            "edges": list(self.edges) if self.edges else None,
            "counts": list(self.counts) if self.counts is not None else None,
            "below": self.below,
            "above": self.above,
            "approx_eps": self.approx_eps,
            "sketch_quantiles": {str(q): v for q, v in (self.sketch_quantiles or {}).items()},
            "sketch_eps": self.sketch_eps,
            "errors": self.errors,
            "total_requests": self.total_requests,
            "uptime_sec": self.uptime_sec,
            "traffic_weight": self.traffic_weight,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DistributionReport":
        sq = d.get("sketch_quantiles")
        if sq:
            sq = {float(k): float(v) for k, v in sq.items()}
        edges = d.get("edges")
        counts = d.get("counts")
        return cls(
            instance_id=str(d["instance_id"]),
            version=str(d.get("version", "")),
            tick=int(d.get("tick", 0)),
            window_start=float(d.get("window_start", 0.0)),
            window_end=float(d.get("window_end", 0.0)),
            window_sec=float(d.get("window_sec", 0.0)),
            kind=str(d.get("kind", "histogram")),
            edges=tuple(float(x) for x in edges) if edges else None,
            counts=[float(x) for x in counts] if counts is not None else None,
            below=float(d.get("below", 0.0)),
            above=float(d.get("above", 0.0)),
            approx_eps=d.get("approx_eps"),
            sketch_quantiles=sq,
            sketch_eps=float(d.get("sketch_eps", 0.03)),
            errors=d.get("errors"),
            total_requests=d.get("total_requests"),
            uptime_sec=d.get("uptime_sec"),
            traffic_weight=d.get("traffic_weight"),
            schema=str(d.get("schema", SCHEMA)),
            note=str(d.get("note", "")),
        )
