# 发布门禁与测试指标采集器（release_gate）

一个**纯 Python 3.11 标准库**实现的发布门禁（release gate）与测试指标采集器，
针对四类真实病态设计并经**已知精确分布的合成流量**验证：

1. **少数实例有高峰**（8 个普通实例 + 2 个携带低频秒级尖峰的高峰实例，高峰流量更大）；
2. **部分实例只返回近似分布**（4× 边界粗桶直方图，或带 ±3% 误差界的分位草图）；
3. **重启后的短窗口**（升级/重启 tick 只有 20s 窗口，正常 tick 为 60s）；
4. **指标缺失**（实例整 tick 不上报、错误计数字段缺失）。

两条不可违反的纪律：

- **绝不把分位点直接平均** —— 跨实例聚合必须合并分布数据（统一对数网格上的计数池化），
  分位数不可加；
- **绝不把缺失指标视为零** —— 缺失 → 覆盖缺口 → `HOLD`，错误指标 `None` 与 `0` 严格区分。

切换期间新旧实例混报按 `(instance_id, version, tick)` 分版本队列处理，
并钉存切换期旧版本累计基线快照，旧实例全部消失后仍可对比。

> 完整量化验证见 [`results/validation_report.md`](results/validation_report.md)
> （由 `python -m release_gate.cli validate` 生成，8 种子 × 9 场景 × 3 策略）；
> 机器可读数据在 [`results/validation_data.json`](results/validation_data.json)。

---

## 1. 快速开始

```bash
# 无第三方依赖，Python 3.11 即可
python3 --version            # 3.11.x

# 全量单元/集成测试（32 个用例，约 35s）
PYTHONPATH=/workspace python3 -m unittest discover -s tests -v

# 端到端验证：真值精度套件 + 8 种子策略实验，生成 results/ 报告（约 2 分钟）
PYTHONPATH=/workspace python3 -m release_gate.cli validate --seeds 8

# 一键脚本（测试 + 验证 + 样例门禁）
bash scripts/run_checks.sh 8

# 对真实/导出的 JSON 批次做门禁判定（退出码 PASS=0 / HOLD=2 / BLOCK=1）
PYTHONPATH=/workspace python3 -m release_gate.cli sample --out examples/sample_batch.json
PYTHONPATH=/workspace python3 -m release_gate.cli check examples/sample_batch.json
```

`check` 读取的批次格式（`examples/sample_batch.json` 是可直接运行的完整样例）：

```json
{
  "candidate_version": "v2.1.0",
  "baseline_version": "v1.0.0",
  "expected_candidate": {"instances": 10, "expected_requests": 1792000},
  "expected_baseline":  {"instances": 10, "expected_requests": 1792000},
  "reports": [ { "instance_id": "i0", "version": "v2.1.0", "tick": 3,
                 "window_sec": 60.0, "kind": "histogram",
                 "edges": [1.0, "..."], "counts": [...], "below": 0, "above": 0,
                 "errors": 7, "total_requests": 4012,
                 "sketch_quantiles": null, "sketch_eps": 0.03 } ]
}
```

报告模型同时支持 `kind="histogram"`（规范细网格或实例侧粗网格）与
`kind="sketch"`（`sketch_quantiles` 锚点 + `sketch_eps` 误差界），
字段定义见 `release_gate/reports.py`，可用 `DistributionReport.from_dict` 直接反序列化。

---

## 2. 模块地图与数据流

```
release_gate/
├── dist.py         可合并分布原语
│                   ├─ CANON_EDGES：1ms~1,000,000ms 的 100 个对数等宽桶（相邻比≈1.148）
│                   ├─ Histogram：计数合并 add_same_grid、显式 rebin_to（桶内对数均匀模型）、
│                   │   对数线性插值分位、渐近对数尺度 SE、分辨率 allowance r 的 RMS 传播
│                   ├─ LognormalMixture：合成流量的已知真值（erf CDF + 对数二分 quantile）
│                   ├─ pooled_truth：按样本量加权的池化真值
│                   └─ naive_average_quantiles：仅作禁止反例保留
├── reports.py      DistributionReport：上报模型、validate()、to_histogram()
│                   ├─ 粗网格 → 规范网格重分箱，分辨率下限 0.5·ln(最大边界比)
│                   └─ sketch 锚点 → 分段质量区间 → 规范直方图（质量守恒，r 携带误差界）
├── collector.py    Collector：按版本留存报告；build_cohort() 按实例聚合并做成熟度/覆盖核算；
│                   pin_baseline()/get_pinned_baseline() 深拷贝钉存基线
├── gate.py         GateRequirements（放行判据显式清单）、GatePolicy.evaluate() 三态决策、
│                   wilson_lower、不确定性感知比率区间、单实例高峰包络、tripwire() L1 绊线
├── sim.py          合成环境：Simulation 逐 tick 虚拟时钟、per-instance 种子 RNG、
│                   9 类已知真值场景工厂、fine/coarse/sketch 三种报告、重启短窗、缺报、尖峰
├── experiment.py   三策略 tick 级对照（tiered / extend_first / pause_now）、
│                   9 场景定义、滚动批次 2→3→5、日程感知预期流量、结局分类与聚合
└── cli.py          validate / check / sample 命令与中文报告渲染
tests/              test_dist.py（8）、test_collector_gate.py（17）、test_sim_validation.py（7）
scripts/run_checks.sh
examples/sample_batch.json
results/            validation_data.json + validation_report.md（生成物，已随验证产出）
```

数据流：

```
实例上报 DistributionReport ──► Collector.ingest（校验 + 按版本/未归属索引）
                              │
                              ▼
              build_cohort(version, tick 窗口, ExpectedCohort)
   每实例：多 tick 报告 → 归一化到 CANON_EDGES → 计数相加（r 做质量加权 RMS）
   成熟度过滤（samples≥500 且累计 window_sec≥120）→ 只让可用实例进入合并
   覆盖核算：instance_coverage / traffic_coverage / unassigned_share / 错误指标完整性
                              │
                              ▼
              GatePolicy.evaluate(candidate, baseline 或钉存快照)
   证据充分性短路（不足→HOLD+清单）→ 分位比率不确定性检验 → 错误率 → 绝对 SLO
   → 单实例高峰包络 → PASS / HOLD / BLOCK
                              │
              tiered 控制器：tripwire 优先；BLOCK 暂停；PASS 推进批次/发布；
                              HOLD 累计到上限升级
```

---

## 3. 核心机制

### 3.1 合并分布，而不是平均分位

分位数是非线性泛函，跨实例平均没有分布意义。本系统在统一的对数网格上**相加桶计数**：

- 同一网格的直方图 `add_same_grid` 逐桶计数相加；分辨率不确定度 `r` 按桶内质量做
  RMS 合成（独立证据的标准不确定度合成），绝不作用于分位点。
- 实例侧粗网格（如 `COARSE_EDGES` 相邻边界比 4）通过显式的「桶内对数均匀」模型
  `rebin_to` 到规范网格；这是**标注了误差模型的近似**：源桶半对数宽的下限
  `r ≥ 0.5·ln(ratio)`（粗网格 ≈ 0.693）被传播到下游区间。
- sketch 锚点（如 p50/p90/p95/p99/p99.9）先重建为带质量的分段区间
  （`n·(q_b−q_a)` 质量、区间内对数摊分），再进入同一合并路径；
  `sketch_eps=0.03` 作为各段 `r` 下限，尾段用更保守的 0.05。

**反例量化**（10 实例舰队解析真值，见 `results/validation_report.md` §3.1）：

| 分位 | 池化真值 | 等权分位平均（禁止） | 计数池化合并 |
|---|---:|---:|---:|
| p50 | 43ms | 43ms（+0.5%） | 43ms（+0.2%） |
| p95 | 82ms | 81ms（−1.2%） | 82ms（+0.7%） |
| p99 | 110ms | 110ms（−0.1%） | 110ms（+0.6%） |
| **p99.9** | **7430ms** | **3565ms（低估 52%）** | **8265ms（+11%）** |

等权平均把 2 个高峰实例（各占 1/10 权重，尽管流量是普通实例 1.6 倍）的 p99.9≈17.3s
与 8 个普通实例的 p99.9≈136ms 直接平均，尾部灾难被彻底稀释；计数池化让尖峰质量
按真实样本数进入队列分布，估计贴近真值。

### 3.2 缺失就是覆盖缺口，不是零

- `DistributionReport.errors: Optional[int]`：`0` 表示零错误，`None` 表示**错误指标没报**
  → 队列 `error_metric_complete=False` → `ERROR_METRIC_MISSING` HOLD。
- 实例缺报（仿真中 `missing_ticks` 直接不产出报告）不会产生任何计数；采集器按
  `ExpectedCohort(instances, expected_requests)`（来自发布计划/服务发现/LB 配额，
  预期量按各实例速率与重启日程逐 tick 折算，重启 tick 只算 1/3 窗）核算：
  - `instance_coverage = 可用实例数 / 计划实例数`（阈值 0.80）；
  - `traffic_coverage = 可用实例样本量 / 窗口预期请求量`（阈值 0.90）；
  - 未达阈值 → `COVERAGE_INSTANCES` / `COVERAGE_TRAFFIC` HOLD，告警逐实例列出
    排除原因（样本不足 / 窗口不足 120s / 空分布）。
- 候选完全没有报告 → `NO_CANDIDATE_DATA` HOLD（`tests/test_collector_gate.py` 覆盖）。

### 3.3 放行判据（显式清单，`GateRequirements`）

只有**分布证据与覆盖量同时达标**，才进入非劣比较；证据不足一律 HOLD：

| 维度 | 放行要求 |
|---|---|
| 分布 | 必须是可合并分布（细/粗直方图或草图）；守卫分位 p50/p95/p99/p99.9 |
| 队列样本 | 候选窗口 ≥ **15,000** 请求 |
| 尾部观测 | 每个守卫分位 `N·(1−q) ≥ 20`（p99.9 至少 20 个超阈观测） |
| 单实例 | 样本 ≥ 500 且累计窗口 ≥ **120s**（20s 重启窗单独不成熟，累计达标后纳入） |
| 实例覆盖 | 可用/计划 ≥ **80%**，且可用实例 ≥ **2** |
| 流量覆盖 | 可用样本/计划预期 ≥ **90%** |
| 版本归属 | 无 version/unknown 的样本占比 ≤ **5%**，超出 `UNASSIGNED_VERSION` HOLD 并隔离 |
| 错误指标 | 每条报告带错误计数；候选错误率 Wilson 下界 > 0.5% → BLOCK；相对基线 ≥2× 且区间支持 → BLOCK |
| 分位非劣 | 对数尺度比率 `r = c/b`，不确定度 `u=√(se_c²+r_c²+se_b²+r_b²)`，95% 区间 `[r_lo,r_hi]=r·e^{±1.96u}`；p50/p95/p99 要求 **r_hi ≤ 放行比**（1.15/1.15/1.10）才 PASS；**r_lo ≥ 阻断比**（1.40/1.35/1.30）→ `*_REGRESSION_CONFIRMED` BLOCK；中间 → `*_GRAY` HOLD |
| p99.9 尾哨兵 | 非严格认证分位：点估计 >1.20 → `Q999_TAIL_WATCH` HOLD；r_lo ≥ 1.50 → BLOCK |
| 绝对 SLO | 候选保守下界 `c·e^{−1.96·se−r}` 突破 p50=120 / p95=220 / p99=320 / p99.9=20000ms → `SLO_*_BREACH` BLOCK；点估计/上界触及 → GRAY HOLD |
| 单实例高峰 | 逐实例 p99：99% 保守下界（z=2.58）> **1500ms** 绝对红线，或 > **5×** 基线最差可用实例 p99 的 95% 上界 → `INSTANCE_Q99_SLO_BREACH` / `INSTANCE_PEAK_REGRESSION` BLOCK；95% 区间边际触及 → GRAY HOLD； always 输出 `INSTANCE_Q99_RANKING` 排行，防止池化稀释少数高峰 |
| L1 绊线 | 最新单 tick、候选 ≥2000 样本：错误率 Wilson(2.58) 下界 > **1%**，或 p99 保守比率下界 ≥ **2.0** → `TRIPWIRE_*` 立即暂停（不等覆盖齐备） |

阈值是按合成舰队**已知真值与抽样/草图噪声标定**的（例如健康高峰实例真实 p99≈142ms、
p99.9≈17.3s；草图+短窗单实例 p99 点估计可抖动到 ~1.2s，但其 99% 下界 ~0.9s，
故确认级红线取 1500ms/5× 包络，边缘抖动只 HOLD）。

### 3.4 切换期新旧混报与基线钉存

- 滚动发布分三批累积：`(i0,i1)` → `(i2,i3,i4)`（含高峰 i2）→ `(i5..i9)`（含高峰 i7）；
  扩批时新批次实例在**下一 tick** 以 V2 重启（产生 20s 短窗）。
- Collector 按版本索引报告；同一实例升级前的 V1 报告留在 V1 队列、升级后的 V2 报告
  进 V2 队列，测试 `test_same_instance_versions_never_pooled` 锁定二者 tick 集合不重叠、
  计数不互混。
- 基线不是只用「当前还活着的 V1 实例」的残缺队列：每个 tick 用**切换期全部 V1 历史**
  （tick 0..t）构建累计队列，满足 ≥6 可用实例且 ≥60,000 样本后 `pin_baseline()`
  深拷贝钉存，并随证据增厚（>2%）刷新。即使所有旧实例随后消失，钉存快照仍覆盖
  完整旧舰队（含两个高峰实例）与长历史；测试 `test_pinned_baseline_deepcopy_survives`
  验证快照不随后续摄入变化。

### 3.5 分层响应策略（本方案）

`tiered` 控制器每个 tick：

1. **L1 绊线**（最新窗口、高置信、严阈值）→ 立即 `pause`；
2. 正式门禁 **BLOCK** → 暂停（取第一个 block finding 作为原因）；
3. **PASS** → 最后一批则发布完成，否则推进下一批；
4. **HOLD** → 同一阶段连续计数，达到 `HOLD_CAP_TICKS=8` →
   `HOLD_CAP_ESCALATE`（暂停推进、升级人工/换细粒度采集）；否则等待补证据。

HOLD 结果携带结构化 findings（缺实例/流量覆盖、未成熟实例及原因、尾段不足数、
错误指标缺失、未归属占比、各分位区间、实例 p99 排行），控制器知道**该补什么**。

---

## 4. 合成验证（已知真实分布）

### 4.1 真值与场景

所有延迟由 `LognormalMixture`（对数正态混合）生成，其 CDF 用 `math.erf`、
分位用对数尺度二分（120 次迭代）精确求逆；模拟器每个实例有独立种子 RNG
（`seed + i*7919`），结果可复现。

| 场景 | 注入病理 | 真值语义 | tiered 种子0结局 |
|---|---|---|---|
| `healthy_fine` | 健康 10 实例舰队，细直方图 | 无回归，应发布 | `correct_release` t=8 |
| `restart_churn` | i0 在 t3 重启短窗 + 扩批短窗 | 健康抖动 | `correct_release` t=8 |
| `missing_reports` | i3 在 t3/t4 缺报 | 健康+采集缺口 | `correct_release` t=9（成熟后） |
| `sketch_healthy` | 全舰队仅 sketch 锚点（±3%） | 近似证据 | `correct_release` 均值 t=9.5（8/8） |
| `coarse_healthy` | 全舰队仅 4× 粗桶 | 分辨率不足 | `evidence_escalation` t=7（HOLD_CAP） |
| `fast_regression` | 全舰队对数均值 +1.10（p99 ~102→~335ms，约 3×） | 急性回归 | `correct_pause_regression` **t=0 绊线** |
| `error_storm` | V2 错误率 0.1%→3% | 错误回归 | `correct_pause_regression` **t=0 Wilson 绊线** |
| `rare_peak_storm` | 高峰 i2/i7 尖峰加重为 3% 质量、μ=ln12000（实例 p99≈17.7s） | 少数高峰恶化 | `correct_pause_regression` 均值 t=5（Q999 确认/包络） |
| `transient_blip` | i0/i1 在 t0 单 tick 变为中位 13s 停滞，t1 自愈 | 单 tick 瞬态 | `acute_event_contained` **t=0 绊线** |

### 4.2 估计精度（4-tick 标准舰队，固定种子；完整表见报告 §3）

- **fine**：p50/p95/p99/p99.9 相对真值误差 0.0% / 0.4% / 0.2% / 6.0%；
  p99 的 95% 区间 `[106.4, 113.7]ms` 覆盖真值 109.8ms。
- **coarse**：点估计是桶内模型值（p99 估计 238ms vs 真值 110ms，但二者同在
  原始粗桶 `[64,256]ms`）；`r_log=0.693`，p99 区间 `[118,478]ms`；
  粗队列与自身比较仍判 HOLD（加样本消不掉分辨率缺陷）。
- **sketch**：p50/p95/p99 误差 2.3% / 1.8% / 11.6%，`r_log=0.030`；
  p99.9 尾部锚点重建误差约 40%，由 r 与尾哨兵保守处理。
- **反例**：朴素等权 p99.9 平均 3565ms（−52%），计数池化 8265ms（+11%）。

自动化测试共 **32 个用例全部通过**：`tests/test_dist.py`（真值数值、单调性/CDF 反演、
计数守恒、大样本恢复、区间覆盖、重分箱质量守恒、空分布抛错而非返回 0、平均法反例）、
`tests/test_collector_gate.py`（版本分队列、缺失 HOLD、错误指标缺失、短窗成熟、
手工健康切换 PASS、钉存深拷贝存活、9 场景种子0结局、高峰包络正反对照）、
`tests/test_sim_validation.py`（三种报告形态的真值恢复、种子0矩阵、
2 种子 sweep 不变量）。

### 4.3 三策略 8 种子对照（最终代码，TICKS=18；节选自报告 §4）

| 场景 | tiered | extend_first（先延长） | pause_now（立即暂停） |
|---|---|---|---|
| healthy_fine | 8/8 发布，t=8，伤害 591 | 8/8 发布，t=11，伤害 829 | 8/8 误暂停 t=3（短窗），伤害 54 |
| restart_churn | 8/8 发布 t=8，伤害 589 | 8/8 发布 t=11，伤害 826 | 8/8 误暂停 t=3 |
| missing_reports | 8/8 发布 t=9，伤害 658 | 8/8 发布 t=11，伤害 825 | 8/8 误暂停 t=3 |
| sketch_healthy | 8/8 发布 t=9.5，伤害 769 | 8/8 发布 t=13.25，伤害 1105 | 8/8 误暂停 t=3 |
| coarse_healthy | 8/8 证据升级 t=7，伤害 64 | 8/8 上限升级 t=12，伤害 104 | 8/8 误暂停 t=3 |
| fast_regression | **8/8 暂停 t=0，伤害 12** | 8/8 暂停 t=3，伤害 49（**4.2×**） | 8/8 暂停 t=0，伤害 12 |
| error_storm | **8/8 暂停 t=0，伤害 249** | 8/8 暂停 t=3，伤害 976（**3.9×**） | 8/8 暂停 t=0，伤害 249 |
| rare_peak_storm | 8/8 暂停 t=5，伤害 534 | 8/8 暂停 t=7，伤害 758 | 8/8 暂停 t=3（短窗规则碰巧），伤害 101 |
| transient_blip | **8/8 t=0 遏制，伤害 8090** | **8/8 错过并放行 t=11，伤害 8912** | 8/8 t=0 遏制，伤害 8090 |

`tiered` 72/72 正确处置（正确率 100%）；`results/validation_data.json` 含
216 条逐种子记录（结局、动作/发布 tick、暴露伤害、暂停原因、最终决策）。

---

## 5. 两种极端策略分别会错过什么

### 5.1 「先延长观测」（extend_first）的盲区

该策略每阶段强制观察 3 个 tick、期间关闭一切信号响应，只有正式门禁 BLOCK/PASS
才动作。量化结果表明它会系统性错过三类场景：

1. **急性回归的前 3 个 tick**：fast_regression 与 error_storm 的伤害分别是
   分层绊线的 **4.2× / 3.9×**（49 vs 12；976 vs 249 个受影响请求），
   因为确认性分布比较需要累积窗口，而绊线本来可以在 t=0 用高置信单窗信号拦截。
2. **短寿命事件被滚动窗口滚走**：`transient_blip` 的尖峰只存在于 t=0；
   extend 在 t=3 才首次裁决，3-tick 滚动窗覆盖 t1..t3，尖峰已不在窗内，
   门禁判健康并继续扩批、最终 t=11 放行 —— **8/8 `missed_acute_event`**，
   约 8.9k 个受影响请求全部暴露。延长观测对「已经结束的事故」在统计上是盲的。
3. **健康发布的固定延迟与证据质量错配**：每个批次无条件多等 3 tick，
   healthy_fine 发布从 t=8 推迟到 t=11（伤害 +40%）；sketch 平均拖到 t=13.25。
   更关键的是，**延长观测不能解决分辨率缺陷**：coarse_healthy 的 r≈0.693 来自
   桶几何而非样本量，再多 tick 区间仍然宽，extend 直到 10 次 HOLD 上限（t=12）
   才升级——比 tiered 的 8 次上限（t=7）更慢。

### 5.2 「立即暂停」（pause_now，朴素阈值派）的盲区与误伤

对照实现刻意使用题目禁止/典型粗暴做法：最新 tick 点估计、各实例 p99 **等权平均**、
无置信区间与样本量门槛的错误率红线，外加「短窗/缺报即暂停」。

1. **重启短窗导致 100% 误暂停**：5 个健康场景 × 8 种子 = **40/40** 都在 t=3
   扩批后新批次的 20s 短窗上触发 `NAIVE_SHORT_WINDOW` 并暂停。短窗是重启的
   正常现象（样本量 1/3），正确处理是成熟度排除 + 累计到 120s；朴素派把采集
   窗口问题当成发布事故，滚动发布在第一批扩批时必然中止。
2. **灵敏但无校准**：它在 fast_regression/error_storm/transient_blip 上确实 t=0
   报警（24/24），但同样的点估计灵敏度在健康舰队的单窗抽样抖动、草图 ±3% 扰动、
   粗桶模型偏差上持续误报；没有区间、没有覆盖分母、没有证据分级。
3. **少数高峰可能被平均稀释**：朴素报警器使用等权 p99 平均（§3.1 的反例），
   在 `rare_peak_storm` 中它 t=3 暂停**只是因为同 tick 撞上扩批短窗规则**，
   并非识别了 i2/i7 的高峰恶化；若没有短窗事件，平均口径对尾部恶化的响应
   远弱于计数池化 + 单实例包络。
4. **粗分布没有认证路径**：其推进规则只看「无报警 + 2 tick + 3000 样本」，
   不区分精确/近似证据；去掉短窗报警后，粗证据会被当作充分证据快速推进。
5. **缺失被当成事故而非缺口**：missing_reports 中 i3 的 t3/t4 缺报被同批
   i2 短窗报警遮蔽；暂停原因不包含「缺哪个实例、缺多少覆盖、需要补什么」，
   恢复只能靠人工排查。

### 5.3 结论：需要的是分层合成，而非二选一

| 信号类型 | 处置层 | 触发 | 动作 |
|---|---|---|---|
| 急性、高置信（严重延迟回归、错误风暴、单 tick 灾难尖峰） | L1 绊线 | 单 tick、≥2000 样本、z=2.58 保守下界越严线 | **立即暂停**（取「立即暂停」派的速度，但带置信门槛避免短窗/抖动误触） |
| 覆盖/质量不足（缺报、短窗未成熟、尾段不足、粗/草图分辨率、版本未归属、错误指标缺失） | L2 证据门禁 | 前置充分性检查失败 | **HOLD + 结构化补证据清单**，推进暂停但不回滚 |
| 灰色非劣区间（差异未达确认线也未过放行线） | L2 不确定性检验 | 区间跨越阈值 | HOLD，随窗口增厚重新裁决 |
| 证据长期无法达标（典型：粗网格分辨率不可由加样消除） | 有界升级 | 同阶段 HOLD 连续 8 tick | `HOLD_CAP_ESCALATE`：暂停推进、升级人工/换细粒度采集 |
| 确认回归（保守下界越阻断线、SLO 确认突破、单实例包络异常） | L2 BLOCK | 高置信 | 立即暂停 |
| 全部判据通过且区间满足非劣 | L2 PASS | — | 推进批次/完成发布 |

这正好回答题目的权衡之问：**先延长观测会错过 t0 级急性事故（强制等待的伤害
4× 级、单 tick 尖峰滚出窗口后永久漏检）并给每次健康扩批固定加延迟，且治不了
分辨率问题；立即暂停会把重启短窗、缺报缺口、近似分布抖动全部误判为事故
（健康场景 40/40 误暂停），其分位平均还会稀释少数高峰。** 分层方案用绊线
保留「立即暂停」的急性响应速度（t=0、伤害与朴素派相同），用覆盖/质量门禁和
不确定性区间把「延长观测」限制在**证据确实不足的灰色区域**且有上限，
最终在 8 种子 × 9 场景上 72/72 正确处置，且健康场景无一误暂停、无一误 BLOCK。

---

## 6. 测试与复现

```bash
# 32 个 unittest 用例（标准库 unittest，无需 pytest）
PYTHONPATH=/workspace python3 -m unittest discover -s tests -v

# 单独运行某个模块
PYTHONPATH=/workspace python3 -m unittest tests.test_dist -v
PYTHONPATH=/workspace python3 -m unittest tests.test_collector_gate -v
PYTHONPATH=/workspace python3 -m unittest tests.test_sim_validation -v

# 重新生成验证报告（默认 8 种子；可 --seeds 2 快速冒烟）
PYTHONPATH=/workspace python3 -m release_gate.cli validate --seeds 8

# 一键
bash scripts/run_checks.sh
```

测试覆盖：分布原语与真值数值（`tests/test_dist.py`）、采集/门禁/端到端场景
（`tests/test_collector_gate.py`）、三种报告形态的真值恢复与策略 sweep 不变量
（`tests/test_sim_validation.py`）。

## 7. 接入真实指标的约定

- 每个实例每个观测窗口一条 `DistributionReport`；延迟单位统一 ms；
  直方图给正递增 `edges` 与等长 `counts`（可使用任意对数网格，采集器会重分箱；
  粗网格请如实保留宽桶，系统会自动施加分辨率不确定性）。
- 草图/分位摘要必须给 `sketch_quantiles`（键为 0~1 分位）与 `sketch_eps`
  （已知相对误差界）及 `total_requests`；裸标量分位不被接受为发布证据。
- `errors` 务必随报告上报；无法取得时用 `None`（触发覆盖 HOLD），不要填 0。
- `version` 使用发布版本字符串；缺失或 `"unknown"` 会被隔离并计入未归属占比。
- 发布计划侧提供 `ExpectedCohort(instances=计划实例数, expected_requests=窗口预期量)`；
  若有重启/缩容日程，预期量应按实际窗口时长折算（实验中的 `expected_volume`
  是可直接参照的实现）。
- 阈值集中在 `GateRequirements`，可按业务 SLO 调整；调整后请重跑
  `cli validate` 与测试，并用 `results/validation_report.md` 的标定数字复核。
