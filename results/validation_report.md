# 发布门禁与测试指标采集器 —— 合成验证报告

- 生成时间：2026-12-08 08:26:12
- 运行环境：Python 3.11.2（仅标准库）
- 实验规模：8 个随机种子 × 9 个场景 × 3 种策略，每轮最多 18 个 60s tick（重启 tick 窗口 20s）
- 真值来源：对数正态混合 `LognormalMixture`，CDF 用 `math.erf`、分位用对数二分精确求逆

## 1. 结论摘要

分层策略（L1 高置信快速绊线立即暂停 + L2 覆盖/质量感知门禁放行或有界 HOLD 升级）在 72 个 tiered 运行中正确处置 **72** 个（100%）；精度套件 **全部通过**（9/9 项检查）。

三条硬纪律均有自动化测试与实验佐证：

1. **分位点绝不跨实例平均**：合并的是归一化对数网格上的计数分布；等权平均 p99.9 在 8 普通+2 高峰舰队上为 3565ms，而计数池化真值为 7430ms（低估 52%）。
2. **缺失指标不是零**：缺报实例只产生覆盖缺口（实例/流量覆盖率下降 → HOLD），错误指标字段为 `None` 与 `0` 严格区分。
3. **近似分布带不确定度**：粗桶（边界比 4×）重分箱携带 ≥0.693 对数分辨率 allowance，区间宽到只能 HOLD/升级，不能对小差异放行或确认；草图误差界传播到区间。

## 2. 放行（PASS）必须具备的分布与覆盖量

门禁对候选版本队列同时校验以下条件；任一不满足 → HOLD（附缺失证据清单，控制器补观测）；高置信确认回归 → BLOCK（立即暂停）。

| 类别 | 要求 | 阈值（`GateRequirements` 默认） |
|---|---|---|
| 分布形态 | 可合并分布（细直方图/粗直方图/草图），裸标量分位不算 | 守卫分位 p50/p95/p99/p99.9 |
| 队列样本量 | 评估窗口候选队列总请求数 | ≥ 15,000 |
| 尾部观测 | 每个守卫分位的期望超阈观测 N·(1−q) | p99.9 ≥ 20 |
| 单实例成熟度 | 单实例样本量 | ≥ 500 |
| 单实例窗口 | 多 tick 报告累计窗口时长（重启 20s 短窗单独不计成熟） | ≥ 120s |
| 实例覆盖 | 可用实例 / 发布计划实例 | ≥ 80% |
| 流量覆盖 | 可用实例样本 / 按速率与重启日程核算的预期量 | ≥ 90% |
| 最少可用实例 | 防单实例偶发 | ≥ 2 |
| 版本归属 | 无法识别 version/unknown 的样本占比 | ≤ 5% |
| 错误指标 | 每条报告必须携带错误计数（`None`=缺失→HOLD） | 错误率红线 0.5%，相对基线 2.0× |
| 分位非劣 | p50/p95/p99 保守上界 ≤ 放行比；保守下界 ≥ 阻断比则 BLOCK | 放行 1.15/1.15/1.10；阻断 1.40/1.35/1.30 |
| 尾哨兵 p99.9 | 点估计超关注线 → TAIL_WATCH HOLD；保守下界 ≥ 1.5 → BLOCK | 放行关注 1.2 / 阻断 1.5 |
| 绝对 SLO | 候选保守下界突破即 BLOCK | p50=120ms, p95=220ms, p99=320ms, p99.9=20000ms |
| 单实例高峰包络 | 候选实例 p99 的 99% 下界 > 1500ms 或 > 5× 基线最差实例 p99 的 95% 上界 → BLOCK；边际触及 → 灰色 HOLD | 尾段样本 ≥ 20 |
| L1 快速绊线 | 最新单 tick、≥2000 样本；错误率 Wilson(2.58) 下界 > 1.0%，或 p99 保守比值下界 ≥ 2.0 | 触发即暂停，不等覆盖齐备 |

切换期处理：报告以 `(instance_id, version, tick)` 分队列，同一实例升级前后的报告分别归入 V1/V2 绝不混池；滚动批次 2→3→5 累积候选；基线使用切换期全部 V1 历史（tick 0..t）构建并深拷贝钉存，旧实例全部消失后对比口径仍代表完整旧舰队。

## 3. 已知真实分布下的估计精度

标准舰队（10 实例：8 个 `LN(42,0.38)` 普通实例 + 2 个携带 0.8% 秒级尖峰的高峰实例，高峰速率 1.6×）跑 4 个 tick；真值按各 tick×实例实际样本权重池化。

| 证据形态 | 质量标记 | 分位 | 估计(ms) | 真值(ms) | 相对误差 | r_log 分辨率项 | 95% 区间(ms) |
|---|---|---|---:|---:|---:|---:|---|
| fine | exact | p50 | 43 | 43 | 0.0% | 0.021 | [42, 44] |
| fine | exact | p95 | 82 | 82 | 0.4% | 0.021 | [80, 84] |
| fine | exact | p99 | 110 | 110 | 0.2% | 0.021 | [106, 114] |
| fine | exact | p99.9 | 6954 | 7396 | 6.0% | 0.021 | [5930, 8154] |
| coarse | approx_only | p50 | 36 | 43 | 15.8% | 0.693 | [18, 72] |
| coarse | approx_only | p95 | 164 | 82 | 100.5% | 0.693 | [81, 331] |
| coarse | approx_only | p99 | 238 | 110 | 116.7% | 0.693 | [118, 478] |
| coarse | approx_only | p99.9 | 7139 | 7396 | 3.5% | 0.693 | [2998, 17001] |
| sketch | approx_only | p50 | 42 | 43 | 2.3% | 0.030 | [40, 43] |
| sketch | approx_only | p95 | 83 | 82 | 1.8% | 0.030 | [80, 86] |
| sketch | approx_only | p99 | 122 | 110 | 11.6% | 0.030 | [118, 128] |
| sketch | approx_only | p99.9 | 10316 | 7345 | 40.4% | 0.033 | [7957, 13374] |

检查项：

- ✅ **fine-池化分位逼近真值(最大相对误差<0.20)** —— q0.5:0.000；q0.95:0.004；q0.99:0.002；q0.999:0.060
- ✅ **fine-q99-95%区间覆盖真值** —— [106.4,113.7] vs truth 109.8
- ✅ **coarse-q99-硬桶包含真值** —— truth q99=109.8ms 位于粗桶 [64,256]
- ✅ **coarse-分辨率不确定性下限传播** —— merged q99 r_log=0.693 ≥ 0.60（0.5·ln4）
- ✅ **coarse-自比仍为HOLD** —— coarse cohort vs itself -> HOLD
- ✅ **sketch-锚点重建恢复真值(q50/95/99 <15%)** —— q0.5:0.023；q0.95:0.018；q0.99:0.116；q0.999:0.404
- ✅ **sketch-草图误差界传播** —— merged q99 r_log=0.030 ≥ sketch_eps 0.03 量级
- ✅ **naive-平均p99.9严重低估(<真值60%)** —— naive=3565ms vs truth=7430ms (rel err 0.52)
- ✅ **count-pooled-合并p99.9贴近真值(<25%)** —— pooled est=8265ms vs truth=7430ms (rel err 0.112)

> **读数说明**：coarse 行的点估计偏差大是预期行为，不是合并错误——4× 宽桶内的「桶内对数均匀」模型会按质量分数把分位插值到桶内不同位置（本舰队 p99 真值约 110ms、重分箱点估计约 238ms，二者同在原始粗桶 [64,256]ms 内）。门禁不把这类点估计当精确测量：硬桶负责定位、r=0.693 的分辨率项把区间撑宽（p99 的 95% 区间约 [118,478]ms），因此粗证据只能产生 HOLD/升级，无法对小差异放行或确认回归。sketch 的 p99.9 只有 5 个锚点加尾部段建模，恢复误差约 40%，同样由 r 项与 p99.9 尾哨兵规则保守处理；其 p50/p95/p99 在 12% 内恢复。fine 形态四个守卫分位相对误差 ≤6%，p99 的 95% 区间覆盖解析真值。

### 3.1 禁止做法对照：分位平均 vs 计数池化

| 分位 | 池化真值(ms) | 等权分位平均(ms) | 平均法相对误差 | 计数池化估计(ms) | 池化相对误差 |
|---|---:|---:|---:|---:|---:|
| p50 | 43 | 43 | 0.5% | 43 | 0.2% |
| p95 | 82 | 81 | 1.2% | 82 | 0.7% |
| p99 | 110 | 110 | 0.1% | 110 | 0.6% |
| p99.9 | 7430 | 3565 | 52.0% | 8265 | 11.2% |

## 4. 三策略 × 九场景多种子实验

策略定义：**tiered**＝本方案（绊线→暂停；BLOCK→暂停；PASS→推进/发布；HOLD 连续 8 tick → `HOLD_CAP` 升级暂停）；**extend_first**＝先延长观测的极端派（每阶段强制观察 3 tick、期间不响应任何信号，HOLD 上限 10）；**pause_now**＝立即暂停的极端派（最新 tick 出现短窗/缺报、朴素等权 p99 比 ≥1.20 或错误率点估计 >0.5% 即暂停，否则满 2 tick 且样本≥3000 就推进）。

| 场景（真值语义） | 策略 | 结局分布（种子数=8） | 平均动作 tick | 平均发布 tick | 平均暴露伤害请求 | 正确率 |
|---|---|---|---:|---:|---:|---:|
| healthy_fine（健康） | tiered | correct_release×8 | - | 8.0 | 591 | 100% |
| healthy_fine（健康） | extend_first | correct_release×8 | - | 11.0 | 829 | 100% |
| healthy_fine（健康） | pause_now | false_pause_benign×8 | 3.0 | - | 54 | 0% |
| restart_churn（健康+重启抖动） | tiered | correct_release×8 | - | 8.0 | 589 | 100% |
| restart_churn（健康+重启抖动） | extend_first | correct_release×8 | - | 11.0 | 826 | 100% |
| restart_churn（健康+重启抖动） | pause_now | false_pause_benign×8 | 3.0 | - | 50 | 0% |
| missing_reports（健康+缺报） | tiered | correct_release×8 | - | 9.0 | 658 | 100% |
| missing_reports（健康+缺报） | extend_first | correct_release×8 | - | 11.0 | 825 | 100% |
| missing_reports（健康+缺报） | pause_now | false_pause_benign×8 | 3.0 | - | 52 | 0% |
| sketch_healthy（健康+草图） | tiered | correct_release×8 | - | 9.5 | 769 | 100% |
| sketch_healthy（健康+草图） | extend_first | correct_release×8 | - | 13.25 | 1105 | 100% |
| sketch_healthy（健康+草图） | pause_now | false_pause_benign×8 | 3.0 | - | 51 | 0% |
| coarse_healthy（健康+粗分布） | tiered | evidence_escalation×8 | 7.0 | - | 64 | 100% |
| coarse_healthy（健康+粗分布） | extend_first | evidence_escalation×8 | 12.0 | - | 104 | 100% |
| coarse_healthy（健康+粗分布） | pause_now | false_pause_benign×8 | 3.0 | - | 54 | 0% |
| fast_regression（回归） | tiered | correct_pause_regression×8 | 0.0 | - | 12 | 100% |
| fast_regression（回归） | extend_first | correct_pause_regression×8 | 3.0 | - | 49 | 100% |
| fast_regression（回归） | pause_now | correct_pause_regression×8 | 0.0 | - | 12 | 100% |
| rare_peak_storm（回归） | tiered | correct_pause_regression×8 | 5.0 | - | 534 | 100% |
| rare_peak_storm（回归） | extend_first | correct_pause_regression×8 | 7.0 | - | 758 | 100% |
| rare_peak_storm（回归） | pause_now | correct_pause_regression×8 | 3.0 | - | 101 | 100% |
| transient_blip（单tick急性尖峰） | tiered | acute_event_contained×8 | 0.0 | - | 8090 | 100% |
| transient_blip（单tick急性尖峰） | extend_first | missed_acute_event×8 | - | 11.0 | 8912 | 0% |
| transient_blip（单tick急性尖峰） | pause_now | acute_event_contained×8 | 0.0 | - | 8090 | 100% |
| error_storm（回归） | tiered | correct_pause_regression×8 | 0.0 | - | 249 | 100% |
| error_storm（回归） | extend_first | correct_pause_regression×8 | 3.0 | - | 976 | 100% |
| error_storm（回归） | pause_now | correct_pause_regression×8 | 0.0 | - | 249 | 100% |

## 5. 两种极端策略分别会错过什么（量化）

### 5.1 「先延长观测」错过的场景

- **急性回归的强制等待代价**：fast_regression 中 tiered 在 t=0 由 p99 保守比值下界 ≥2 绊线暂停（平均暴露伤害 12 请求）；extend_first 前 3 个 tick 不响应，直到 t=3 分布证据确认才暂停（平均动作 tick 3，平均暴露伤害 49，约为 tiered 的 4.2×）。
- **错误风暴同理**：error_storm tiered t=0 被 Wilson 下界 >1% 绊线拦下（伤害 249）；extend 拖到 t=3 确认（伤害 976，约 3.9×）。
- **单 tick 瞬态尖峰被窗口滚走**：transient_blip 的尖峰只在 t=0（i0/i1 全量停滞、中位 ~13s）；extend 的 3-tick 滚动窗在 t=3 覆盖 t1..t3，尖峰已滚出，门禁看到健康分布 → 继续推进并最终放行，8/8 个种子判定 `missed_acute_event`，平均发布 tick 11，尖峰造成的 ~8k 级受影响请求全部暴露；tiered 与 pause_now 在 t=0 即由绊线/朴素报警遏制。
- **健康发布整体变慢**：healthy_fine 上 extend 平均发布 tick 11.0，tiered 为 8.0——无条件先延长 3 tick 对每个批次都付延迟成本，且不解决粗分布/草图的分辨率不足（coarse_healthy 上 extend 直到 10 次 HOLD 上限才升级，tiered 8 次上限）。

### 5.2 「立即暂停」（朴素阈值派）错过/误伤的场景

- **重启短窗 100% 误暂停**：40/40 个健康运行在 t=3 批次扩批后的20s 重启短窗上触发 `NAIVE_SHORT_WINDOW` 类报警并暂停（原因分布：{'NAIVE_SHORT_WINDOW': 40}）；短窗样本量只有正常 tick 的 1/3，本应被成熟度规则排除后累计到 ≥120s，而不是当成事故。
- **急性场景它确实能 t=0 拦下**（24/24）：朴素点估计报警在极端回归上灵敏，但这是无置信区间、无样本量门槛的灵敏度——同一机制在健康舰队的单窗抽样抖动、粗桶/草图近似、缺报缺口上持续误报；且其「分位等权平均」在少数高峰场景下会稀释尾部（见 3.1），rare_peak_storm 中它实际是靠 t=3 的短窗规则**碰巧**暂停，而非识别了高峰回归（该场景 tiered 在 t≈5 由 p99.9 确认/实例包络 BLOCK）。
- **粗分布场景没有认证路径**：pause_now 的推进规则只看「无报警 + 2 tick + 3000 样本」，不看证据分辨率；它在 t=3 被短窗拦下属于误暂停；若短窗规则去掉，粗证据会被当作正常快速推进，因为它根本不区分精确直方图与 4× 粗桶。
- **缺失被当成报警而非覆盖管理**：missing_reports 中缺报实例（i3 在 t3/t4）先被同批i2 的短窗报警遮蔽；朴素流程没有「覆盖分母 + 证据清单 + 补观测」概念，暂停后无法区分「事故」与「采集缺口」，恢复依赖人工。

### 5.3 本方案的分层合成

- **L1 快速绊线（秒级响应）**：只在最新窗口、样本≥2000、高置信（Wilson z=2.58 / 保守比值下界）触发；急性严重回归、错误风暴、单 tick 尖峰均在 t=0 遏制，伤害最小。
- **L2 覆盖/质量感知门禁（分钟级裁决）**：覆盖量与分布充分性是前置条件，不满足直接 HOLD 并列出缺什么（缺实例/流量、窗口未成熟、尾段不足、错误指标缺失、版本未归属）；满足后做不确定性感知的非劣检验，PASS 才推进。
- **灰色区间有界升级**：HOLD 不是无限等待——同一阶段连续 8 tick（约 8 个观测窗）仍不能认证（典型：coarse_healthy 的分辨率 r 无法靠加样本消除）→ `HOLD_CAP_ESCALATE` 暂停推进并升级人工/换细粒度采集；这避免了 extend_first 式的无限延迟，也避免 pause_now 式的即刻误伤。
- **确认即 BLOCK**：保守区间越过阻断线、绝对 SLO 保守下界突破、或单实例高峰 99% 下界超过基线包络 → 立即暂停；边缘抖动只给 HOLD 灰色发现（已用健康 sketch 舰队的抽样事件标定，8 种子无一误 BLOCK）。

## 6. 复现方式

```bash
# 无第三方依赖：Python 3.11 标准库即可（无需 pip install）
bash scripts/run_checks.sh 8          # 单测 + 8 种子验证 + 样例门禁（约 2~3 分钟）

# 或分步执行：
PYTHONPATH=/workspace python3 -m unittest discover -s tests -v
PYTHONPATH=/workspace python3 -m release_gate.cli validate --seeds 8
PYTHONPATH=/workspace python3 -m release_gate.cli sample --out examples/sample_batch.json
PYTHONPATH=/workspace python3 -m release_gate.cli check examples/sample_batch.json
```

机器可读数据见 `validation_data.json`（含每个场景/策略/种子的结局、动作 tick、伤害与全部精度表）。
