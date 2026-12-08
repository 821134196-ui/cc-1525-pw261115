"""分布原语测试：合并守恒、分位正确性、重分箱、已知真值对照、错误反例。"""

import random
import unittest

from release_gate.dist import (
    CANON_EDGES,
    Histogram,
    naive_average_quantiles,
    pooled_truth,
)
from release_gate.sim import (
    COARSE_EDGES,
    bin_samples,
    normal_latency,
    peaky_latency,
)


class TestGroundTruth(unittest.TestCase):
    def test_lognormal_known_quantiles(self):
        normal = normal_latency()  # LN(mu=ln42, sigma=0.38)
        self.assertAlmostEqual(normal.quantile(0.50), 42.0, delta=0.5)
        # p99 = 42 * exp(2.3263 * 0.38) ≈ 101.7
        self.assertAlmostEqual(normal.quantile(0.99), 101.7, delta=2.0)
        # p99.9 = 42 * exp(3.0902 * 0.38) ≈ 135.9
        self.assertAlmostEqual(normal.quantile(0.999), 135.9, delta=4.0)

        peaky = peaky_latency()
        # 高峰实例 p99 仍在主体分量内（尖峰质量仅 0.8%），约 142ms
        self.assertAlmostEqual(peaky.quantile(0.99), 142.2, delta=8.0)
        # p99.9 落入 0.8% 尖峰分量，约 17.3s
        self.assertAlmostEqual(peaky.quantile(0.999), 17_281.0, delta=2_000.0)

    def test_quantile_monotone_and_cdf_inverse(self):
        mix = peaky_latency()
        levels = (0.5, 0.9, 0.95, 0.99, 0.999)
        qs = [mix.quantile(q) for q in levels]
        self.assertTrue(all(qs[i] < qs[i + 1] for i in range(len(qs) - 1)))
        for q, x in zip(levels, qs):
            self.assertAlmostEqual(mix.cdf(x), q, delta=2e-4)


class TestHistogramMerge(unittest.TestCase):
    def _hist_from_samples(self, samples, edges=CANON_EDGES):
        counts, below, above = bin_samples(samples, edges)
        return Histogram(edges=edges, counts=counts, below=below, above=above)

    def test_count_conservation_and_add_merge(self):
        rng = random.Random(1)
        s1 = [normal_latency().sample(rng) for _ in range(5000)]
        s2 = [peaky_latency().sample(rng) for _ in range(3000)]
        h1 = self._hist_from_samples(s1)
        h2 = self._hist_from_samples(s2)
        self.assertAlmostEqual(h1.total(), 5000, delta=0.01)
        self.assertAlmostEqual(h2.total(), 3000, delta=0.01)
        merged = h1.add_same_grid(h2)
        self.assertAlmostEqual(merged.total(), 8000, delta=0.01)
        for a, b, c in zip(h1.counts, h2.counts, merged.counts):
            self.assertAlmostEqual(c, a + b)
        self.assertAlmostEqual(merged.below, h1.below + h2.below)
        self.assertAlmostEqual(merged.above, h1.above + h2.above)

    def test_quantile_recovers_large_sample_truth_fine(self):
        rng = random.Random(42)
        truth = normal_latency()
        samples = [truth.sample(rng) for _ in range(120_000)]
        h = self._hist_from_samples(samples)
        for q, tol in ((0.50, 0.03), (0.95, 0.04), (0.99, 0.06), (0.999, 0.12)):
            qp = h.quantile(q)
            tq = truth.quantile(q)
            rel = abs(qp.value - tq) / tq
            self.assertLess(rel, tol, f"q={q}: est={qp.value:.1f} truth={tq:.1f} rel={rel:.3f}")

    def test_quantile_interval_covers_truth_fine(self):
        rng = random.Random(7)
        truth = peaky_latency()
        # 池化两个不同分布的实例，验证 pooled_truth 口径
        segments = [(80_000, normal_latency()), (16_000, peaky_latency())]
        pooled = pooled_truth(segments)
        samples = []
        for w, mix in segments:
            samples.extend(mix.sample(rng) for _ in range(w))
        h = self._hist_from_samples(samples)
        for q in (0.50, 0.95, 0.99):
            qp = h.quantile(q)
            tq = pooled.quantile(q)
            self.assertLessEqual(qp.lo(), tq * 1.05, f"q={q} lo={qp.lo():.1f} truth={tq:.1f}")
            self.assertGreaterEqual(qp.hi(), tq * 0.95, f"q={q} hi={qp.hi():.1f} truth={tq:.1f}")

    def test_rebin_mass_conservation(self):
        rng = random.Random(3)
        samples = [peaky_latency().sample(rng) for _ in range(20_000)]
        counts, below, above = bin_samples(samples, COARSE_EDGES)
        coarse = Histogram(edges=COARSE_EDGES, counts=counts, below=below, above=above)
        rebinned = coarse.rebin_to(CANON_EDGES, r_override=0.693)
        self.assertAlmostEqual(rebinned.total(), coarse.total(), delta=1e-6)
        self.assertEqual(len(rebinned.counts), len(CANON_EDGES) - 1)
        # 粗桶硬边界信息仍可定位分位所在源桶
        qp_coarse = coarse.quantile(0.99)
        self.assertLessEqual(qp_coarse.lo_bucket, 256.0 + 1e-9)
        self.assertGreaterEqual(qp_coarse.hi_bucket, 64.0 - 1e-9)

    def test_empty_histogram_raises_not_zero(self):
        h = Histogram(edges=CANON_EDGES, counts=[0.0] * 100)
        with self.assertRaises(ValueError):
            h.quantile(0.99)


class TestNaiveAverageContrast(unittest.TestCase):
    def test_naive_average_misses_pooled_tail(self):
        """错误做法：等权平均各实例 p99.9，会被少数高峰实例的权重/角色扭曲。

        10 实例舰队（8 普通 + 2 高峰，高峰流量 1.6×）：
        真值池化 p99.9 ≈ 7430ms；等权分位平均 ≈ 3565ms（低估约 52%）。
        正确的计数池化合并应接近真值。
        """
        fleet = []
        per_instance_q = {}
        segments = []
        for i in range(10):
            iid = f"i{i}"
            peaky = iid in ("i2", "i7")
            mix = peaky_latency() if peaky else normal_latency()
            rate = 6400 if peaky else 4000
            fleet.append(mix)
            per_instance_q[iid] = {q: mix.quantile(q) for q in (0.99, 0.999)}
            segments.append((rate, mix))
        pooled = pooled_truth(segments)
        naive = naive_average_quantiles(per_instance_q)
        truth_p999 = pooled.quantile(0.999)
        self.assertAlmostEqual(truth_p999, 7430.0, delta=600.0)
        self.assertLess(naive[0.999], truth_p999 * 0.65)  # 严重低估
        # 而把各实例大样本直方图计数池化后的估计贴近真值
        rng = random.Random(123)
        samples = []
        for (w, mix) in segments:
            samples.extend(mix.sample(rng) for _ in range(int(w * 3)))  # 3 tick
        counts, below, above = bin_samples(samples, CANON_EDGES)
        merged = Histogram(CANON_EDGES, counts, below, above)
        est = merged.quantile(0.999).value
        self.assertLess(abs(est - truth_p999) / truth_p999, 0.25)


if __name__ == "__main__":
    unittest.main()
