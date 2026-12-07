# ms-swift-gsm8k 复核报告（2026-12-07）

复核对象：`/ai/sjq/ms-swift-gsm8k`（Qwen2.5-1.5B-Instruct + GSM8K，SFT → GRPO → PPO）。
所有新实验在单卡 A800（GPU 0）上完成，评测集为官方 test 1319 题，贪心解码，seed 42。

## 0. 结论摘要

1. **评测器确实低估了 base，而且幅度远超预期。** 同一批 256-token 生成，只改答案抽取：33.36% → 55.34%。把长度放到 512：61.41%。把提示从 "brief" 换成 "step by step"：67.10%。
2. **原来的"SFT +17.59pp"在统一协议下是 −4.17pp（256）到 −10.24pp（512）。** SFT、GRPO（两种奖励）、PPO 四个模型全部落在 48.8%–51.2%，都低于 base 本身。之前那 17.59pp 主要来自**格式适配 + 抽取失败**，不是数学能力。
3. **"删除数学计算表达式"这条不成立**：GSM8K 里 23,716 处 `<<...>>` 中有 23,565 处紧跟在 `=` 或 `$` 之后，删除标记后原文仍是 `48/2 = 24`，算式没有被删掉。按建议改成"保留表达式"反而产生 `48/2 = 48/2=24` 的重复文本，实测更差（48.82%）。
4. **PPO 的生成配置问题成立，另有一个独立缺陷（归因已更正）**：`top_p` 被 1.0 覆盖成 0.9（日志有 transformers 自己的警告）；另一个缺陷是模型 `generation_config` 自带的 `repetition_penalty=1.1` 只在采样路径生效。第一次更新前 `val/ratio` 已经是 0.984、第 0 步 KL=3.19 由此而来。**勘误**：本报告最初把第二个缺陷写成「rollout 的 old-log-prob 没有除以温度」，这是错的——`output.scores` 保存的是过完 warper 的 logits，温度已经乘过，再除是双重缩放（fp32 探针：`rep_pen=1.0` 时与 `raw/T` 差 2e-6，与 `raw` 差 0.041）。
5. **复核意见逐条对照**

| # | 复核意见 | 结论 | 关键证据 |
|---|---|---|---|
| 1 | 评测器低估 base | **成立，且更严重** | 33.36% → 55.34%（256）→ 61.41%（512）→ 67.10%（step-by-step）；621 道"解析失败"里 290 道其实答对 |
| 2 | 预处理删掉了计算表达式 | **不成立** | 23,565/23,716 处标注紧跟 `=`/`$`，strip 后仍是 `48/2 = 24`；按建议 restore 反而重复算式，实测 48.82% |
| 3 | SFT 数据太少、无验证集 | **前半成立、后半是主因** | 无 `val_dataset`、50 步（成立，已修）；但 1600→4000 只 +0.61pp（CI 跨 0），真正原因是目标只有 93 token |
| 4 | GRPO 奖励改造无收益 | **成立，但根因在起点** | 所有 GRPO 都在 50.4–50.6%，起点 SFT 本身 51.18%；group 4→8 把零方差组 43.8%→25.6%，80 步内准确率 64.0→65.0（不显著） |
| 5 | PPO 生成配置被覆盖 | **成立，且另有一个独立缺陷** | `top_p` 1.0→0.9（日志 666-667 行）；另有 `repetition_penalty=1.1` 只在采样路径生效，造成 `val/ratio=0.984`、第 0 步 KL=3.19；显式固定生成配置后 ratio≈1、KL≈0 |

6. **真正的瓶颈是 SFT 的目标文本太短**：GSM8K 参考答案平均 93 token，base 自己写出来的是 166–231 token。用 93 token 的答案做 SFT，模型学会"想 90 个 token 就收尾"，准确率被钉在 50% 左右。第 6 节用自蒸馏长 CoT（RFT）验证这个解释。

---

## 1. 问题 1：评测器低估 base（成立，且比预期严重）

### 1.1 旧实现的四个缺陷

| 缺陷 | 表现 | 实测影响（base test） |
|---|---|---|
| FALLBACK 只认行首 `answer`/`final answer`/`####` | `The answer is 42 apples.` 抽不出 | 50 例落在 cue 层 |
| `numeric()` 不接受 `$`/单位 | `<answer>$221</answer>` 被判解析失败 | 56 例，其中 41 例其实答对 |
| `\boxed{}` 只在最后一行找 | `\boxed{540}.`、`\( \boxed{260} \)` 漏 | 12 例，9 例答对 |
| 没有数字兜底 | 大量 prose 结论抽不出 | 481 例，211 例答对 |

### 1.2 新实现（`verify.py`，已上线）

分层抽取，逐层降级，`inspect()` 保持向后兼容，新增 `analyze()` 返回层级：

1. `tag`：最后一个 `<answer>...</answer>`（现在接受 `$`、千分位、单位）
2. `boxed`：最后一个 `\boxed{...}`（不再限定最后一行）
3. `cue`：`the answer is` / `answer:` / `####` 后紧跟的数字
4. `tail`：以等式结尾的结论，如 `= 540`、`= 260.`、`= 260 \]`
5. `last`：全文最后一个数字（lm-eval `flexible-extract`、Qwen2.5-Math parser 的 `use_last_number=True` 同款兜底）

1–4 层算 "conservative"（模型明确给出了答案陈述），1–5 层算 "lenient"（统一口径）。`score()` 默认 conservative，`policy="lenient"` 切到统一口径；两种口径都保留，便于报告"抽取口径敏感性"。

### 1.3 四指标结果（官方 test，n=1319）

| 模型 | 协议 | Parse Rate | Format Acc | Cond. Acc | Overall Acc | 触顶率 | 平均 token |
|---|---|---|---|---|---|---|---|
| Base（旧评测器） | legacy | 52.92 | 29.72 | — | **33.36** | 17.13 | 166.6 |
| Base @256 "brief" | lenient | 100.00 | 29.72 | 55.34 | **55.34** | 17.13 | 166.6 |
| Base @256 "brief" | conservative | 63.23 | 29.72 | 62.25 | 39.35 | 17.13 | 166.6 |
| Base @512 "brief" | lenient | 100.00 | 31.39 | 61.41 | **61.41** | 0.76 | 179.4 |
| Base @512 "brief" | conservative | 71.65 | 31.39 | 62.01 | 44.43 | 0.76 | 179.4 |
| Base @512 "step by step" | lenient | 100.00 | 24.87 | 67.10 | **67.10** | 1.36 | 231.0 |
| SFT 1600 | lenient | 100.00 | 98.03 | 51.18 | **51.18** | 0.45 | 86.8 |
| SFT 1600 | conservative | 98.64 | 98.03 | 51.72 | 51.02 | 0.45 | 86.8 |
| GRPO numeric | lenient | 100.00 | 98.03 | 50.42 | 50.42 | 0.53 | 86.9 |
| GRPO shaped | lenient | 100.00 | 98.18 | 50.57 | 50.57 | 0.53 | 86.5 |
| PPO | lenient | 100.00 | 98.10 | 50.04 | 50.04 | 0.38 | 85.2 |
| SFT-E（4000，restore，2e-5，step-by-step） | lenient | 100.00 | 97.57 | 48.82 | 48.82 | 0.15 | 101.5 |
| SFT-B（4000，strip，1e-4） | lenient | 100.00 | 99.39 | 51.78 | 51.78 | 0.00 | 90.5 |
| **RFT（1251 条自蒸馏长 CoT，2e-5）** | lenient | 100.00 | 93.40 | 63.31 | **63.31** | 1.44 | 229.0 |

配对 bootstrap（2000 次，同一批题）：

```
base@512  - base@256        : +6.07pp  CI [+4.78, +7.51]
base@cot  - base@brief(512) : +5.69pp  CI [+2.81, +8.42]
SFT       - base@256        : -4.17pp  CI [-7.28, -1.14]
SFT       - base@512        : -10.24pp CI [-13.34, -7.28]
GRPO-shap - base@512        : -10.84pp CI [-13.95, -7.81]
RFT       - SFT             : +12.13pp CI [+9.17, +14.94]
RFT       - base@cot(512)   : -3.79pp  CI [-6.52, -1.14]
RFT       - base@brief(512) : +1.90pp  CI [-0.83, +4.62]
```

### 1.4 621 道"无法解析"里到底有多少答对

按新抽取器分层统计（旧抽取器失败、新抽取器能取到值的）：

| 新层级 | 数量 | 其中正确 | 正确率 |
|---|---|---|---|
| tag（带 `$`/单位） | 56 | 41 | 73.2% |
| boxed | 12 | 9 | 75.0% |
| cue（"the answer is …"） | 50 | 25 | 50.0% |
| tail（等式结尾） | 22 | 4 | 18.2% |
| last（正文最后一个数字） | 481 | 211 | 43.9% |
| **合计** | **621** | **290** | **46.7%** |

即：**621 道"解析失败"里有 290 道（46.7%）其实答对了**，这就是 33.36% → 55.34% 的 22 个点的主要来源。

### 1.5 dev 与 test 的差异（只报 test）

dev 的 200 题来自 GSM8K **train** 切分，且可能被上游预训练见过，因此会系统性偏高：base 在 dev 上 brief 63.50 / step-by-step 79.00，而 test 上分别是 61.41 / 67.10 —— step-by-step 时 dev 比 test 高 12pp。本报告除个别早停决策外只用官方 test。

### 1.6 口径建议

- 主口径用 lenient（最后一个数字），与 lm-eval `flexible-extract`、Qwen2.5-Math 官方 parser 一致，也保证 base 与 SFT 用同一把尺子。
- 同时报 conservative / format / parse，避免"conditional accuracy 的样本选择偏差"被当成模型能力。
- 不要用 Qwen 官方 73.2% 直接算差距：官方表是 4-shot（[arXiv:2412.15115](https://arxiv.org/abs/2412.15115) Table 10），且报告未复述 instruct 表的 shot 数与是否 CoT；lm-eval 是 5-shot greedy。本项目的 0-shot 自定义 prompt 与之不可比。

---

## 2. 生成长度：256 → 512 是真实损失，1024 不必要

| 长度 | Overall | 触顶率 | 平均 token |
|---|---|---|---|
| 256 | 55.34 | 17.13% | 166.6 |
| 512 | 61.41 | 0.76% | 179.4 |

截断带来的损失是 **+6.07pp（CI [+4.78,+7.51]）**，且 512 时触顶率已降到 0.76%，按此趋势 1024 最多再收 <1pp，所以没有把 1024 跑完（脚本 `len-ablation.sh` 保留，可随时补跑）。SFT 侧 256 的触顶率只有 0.45%，长度对它没有影响——这本身就说明"SFT 模型输出太短"。

---

## 3. 问题 2：删除计算表达式（不成立）

对 GSM8K train 7473 条统计 `<<expr=result>>` 的上下文：

| `<<` 前一个非空字符 | 数量 |
|---|---|
| `=` | 18,166 |
| `$` / `£` / `€` | 5,399 |
| 其他（`S +`、`First hour:` 等） | 151 |
| **句子开头（会丢失算式的唯一情形）** | **0** |

所以 `re.sub(r"<<[^<>]*>>", "", reasoning)` 之后原文依然完整：

```
原始: Natalia sold 48/2 = <<48/2=24>>24 clips in May.
旧处理: Natalia sold 48/2 = 24 clips in May.        ← 算式和结果都在
```

复核意见里举的 `Janet has 16 eggs per day. <<16-3-4=9>>9 She has 9 eggs left.` 这种"句子开头挂算式"的样本在 GSM8K 里**不存在**。

按建议实现的 `restore`（保留表达式、去掉重复结果）会把上面这句变成：

```
Natalia sold 48/2 = 48/2=24 clips in May.
```

即算式重复了两遍。用这种数据训练（4000 条、step-by-step、lr 2e-5，run `sftE`）得到 **48.82%**，比不改（1600 条 brief 基线 51.18%）还低，模型输出里也真的学会了 `12/2=12/2=6` 这种重复写法。

代码里保留了 `prepare_next.py --calc {strip,restore,keep}` 供复现，**建议默认继续用 strip**。这一项不值得再占用一次 SFT 实验。

---

## 4. 问题 3：SFT 数据量与验证集（成立）

现状（`run.sh` sft 分支）：1600 条、1 epoch、`4×4×2=32` 有效批 → 50 步；没有 `--val_dataset`，只保存最后 checkpoint，无法选模型。

已改：

- `prepare_next.py --profile v2`：SFT 扩到 **4000 / 5000**（在原有 0–1600 之外接上 3800–6200 / 3800–7200，**不改动 dev/test/rollout/RM 的任何一条**，保证新旧实验可比），并划出 **273 条真正的 SFT 验证集**（7200–7473，与 SFT 完全不重叠）。
- `run_sft.sh`：加 `--val_dataset`、`--eval_strategy epoch`、固定 checkpoint 路径、自动 merge + 评测。
- 数据长度分布（token，Qwen tokenizer）：

| 数据 | 条数 | 目标均值 | p95 | 超 768（prompt+target） |
|---|---|---|---|---|
| 原 sft.jsonl | 1600 | 93.0 | 176 | 0 |
| v4_strip（4000，brief） | 4000 | 86.2 | 163 | 0 |
| v5_cot（4000/5000，step-by-step） | 4000/5000 | 113.7 | 211 | 0 |

实测（`run_sft.sh sftB`，4000 条、同配方 1e-4、1 epoch = 250 步）：

| 配置 | 条数 | 步数 | Overall(test) |
|---|---|---|---|
| SFT-1600（原） | 1600 | 50 | 51.18 |
| SFT-B（4000） | 4000 | 250 | 51.78 |

**+0.61pp，CI [−1.74, +3.03]**，即数据量翻 2.5 倍、步数翻 5 倍，准确率没有任何实质变化。

结论：**数据量不是主因**，瓶颈是目标文本的长度与风格（第 6 节）。

> 踩坑记录：我第一版 `prepare_next.py --calc strip` 的正则把标注后面的结果数字一起吃掉了（`48/2 = <<48/2=24>>24` → `48/2 =`），训练出来的模型会写 `There are 12/2= blue fish.`，dev 直接掉到 45%。已修正为只删 `<<...>>` 标记并重新训练。**任何数据清洗改动都要先 `head` 几条训练样本原文看一眼**——这类错误在 loss 曲线上完全看不出来。

---

## 5. 问题 4 / 问题 5

### 5.1 GRPO（P1）

`grpo-v2` 的结论仍然成立且有价值：动态采样把零方差组从 50.16% 降到 22.03%，代价 2.15× 时间；holdout 1000 题准确率 63.0% vs 63.7%（CI 覆盖 0）。**但它的起点 `runs/sft-merged` 本身只有 51.2%（统一口径）**，GRPO 只是在这个低起点附近 ±0.5pp 抖动——继续调奖励权重、group size、动态采样，天花板仍被 SFT 锁死。建议先把起点修好（第 6 节），再回来做 group size 对照。

### 5.1b Group size 4 → 8（新增实验）

同样从 `runs/sft-merged` 出发、同样 80 步、lr 5e-6、beta 0.04、temperature 0.9，只把 `--num_generations` 从 4 改成 8（`grpo-g8.sh`，16 条/步 = 2 组）：

| 指标 | group=4（pilot-uniform） | group=8（本次 160 组） |
|---|---|---|
| 零方差组比例 | 43.75% | **25.62%** |
| EffectiveGroupRate | 56.25% | **74.38%** |
| 采样成本 | 1× | 2× token/题 |
| dev 准确率（80 步） | 64.0 | 65.0 |

方向符合预期（组越大越容易有区分度），但 80 步、单种子的 1pp 差异不构成结论；真正的收益要等 SFT 起点修好后再测。注意 pilot 只有 32 组、本次 160 组，两个比例不能当严格对照。

### 5.2 PPO：两个独立 bug（成立）

**(a) `top_p` 被模型自带的 generation_config 覆盖**

- trl 0.24.0 `ppo_trainer.py:413` 构造 `GenerationConfig(top_p=1.0, top_k=0, temperature=0.9+1e-7, do_sample=True)`，没传 `use_model_defaults`；
- transformers 4.57.6 在 `use_model_defaults=None` 且模型 `generation_config.transformers_version >= 4.50` 时逐字段回填模型侧默认值，`top_p=1.0` 恰好等于全局默认 → 被换成 0.9；
- ms-swift 的 `Template.generate` 会设 `use_model_defaults=False`，但 **PPO 的 rollout 走 trl 的 `batch_generation`，不经过 Template**；
- 运行时铁证（`runs/ppo.log:666-667`）：

```
`generation_config` default values have been modified to match model-specific defaults:
{'top_p': 0.9, 'pad_token_id': 151643, ...}
```

**(b) 温度不对称（新发现）**

trl 里 rollout 的 old-log-prob 直接用 `output.scores` 的原始 logits（`ppo_trainer.py:489`），而 ref/new log-prob 都除以了 `args.temperature + 1e-7`（`:500`、`:609`）。于是权重没变时 `ratio = exp(logp_T/logp_1)` 也不等于 1：

```
runs/ppo.log:672-675  val/ratio = 0.9843 / 0.9791 / 0.9830 / 0.9834
```

（前 4 个 micro-batch 都在第一次 optimizer.step 之前，理论上必须严格等于 1.0。）

影响：`ratio` 起点偏 0.98、clip 永不触发（`clipfrac≈0.001`）、`objective/kl` 与采样分布不一致，PPO 的优化目标不是它以为的那个目标。

修复（`ppo-fix.sh`，已实跑验证，日志 `runs/ppo-fixed.log`）：

1. 配置层：`--top_p 1.0 --top_k 0`，让 swift 重建的 `model.generation_config` 与 trl 意图一致；
2. 代码层：在 `trl/trainer/ppo_trainer.py` 的 old-log-prob 前补 `logits = logits / (args.temperature + 1e-7)`（备份 `ppo_trainer.py.orig`）。

修复前后（同样 16 条 prompt 的 ppo-smoke）：

| 指标 | 修复前 `runs/ppo.log` | 修复后 `runs/ppo-fixed.log` |
|---|---|---|
| `generation_config` 覆盖警告 | `{'top_p': 0.9, pad/bos/eos}` | 只剩 `{pad_token_id, bos_token_id, eos_token_id}`（良性） |
| 第一步 `val/ratio` | 0.9843 | **1.0028** |
| 第一步 `objective/kl` | 3.19（此时 policy≡ref，应为 0） | **−0.037** |
| `policy/clipfrac_avg` | 0.001（clip 从不触发） | 0.023（开始正常触发） |

`objective/kl` 这一行是最有力的证据：第 0 步 policy 就是 ref 本身，KL 必须≈0；旧管线报 3.19，说明 old-log-prob 与 ref-log-prob 根本不在同一个分布里。

---

## 6. 新实验：SFT 的目标文本才是瓶颈（RFT）

假设：GSM8K 参考答案 93 token，base 自己写 166–231 token；用短答案 SFT = 教模型"少想"，准确率被压到 50%。

做法（`gen_rft.py`）：用 base 在同样的 1600 道 SFT 题上、以 step-by-step 提示生成 512 token，保留抽取答案正确的（拒绝采样），把 `<answer>` 标签补到末尾作为 assistant 目标，再按同样配方 SFT（1 epoch，lr 2e-5，rank 16）。

结果：1600 道题里 1251 道（78%）base 自己答对，用这 1251 条长 CoT 做 SFT，5 分钟训完 79 步，**test 63.31%（+12.13pp，CI [+9.17,+14.94]）**，格式合规率 93.4%，平均 229 token。与 base+step-by-step（67.10）只差 3.79pp（CI [−6.52,−1.14]），与 base+brief@512（61.41）打平（+1.90pp，CI 跨 0）。也就是说：**同一批题、同一个模型，只换 SFT 目标文本，就能把 51% 拉回 63%，并且顺带拿到格式**。

| 配置 | 目标风格 | Overall(test) |
|---|---|---|
| base，step-by-step，512 | 自生成长 CoT | 67.10 |
| SFT 1600（GSM8K 短解） | 93 token | 51.18 |
| SFT-E 4000（restore，step-by-step） | 114 token（重复算式） | 48.82 |
| SFT-B 4000（同配方加数据） | 86 token | 51.78 |
| **RFT（自蒸馏长 CoT，1251 条）** | **229 token** | **63.31**（dev 73.50） |

---

## 7. 建议的下一步（按 ROI）

1. **先把评测口径固定下来**（本仓库已改）：lenient 主口径 + 四指标 + 同 prompt 同长度对照。任何新结论都必须在这个口径下重算。
2. **把 RFT 变成新的基线**：1251 条自蒸馏长 CoT → 63.31%。可以再扩大拒绝采样池（rollout 1200 条 + 未用的 2000 多条 train 题）、加 1 epoch，目标 65%+。
3. **SFT 之后才谈 GRPO**：从 RFT（63%）而不是从旧 SFT（51%）出发，group size / 动态采样 / 难度采样的对照才有意义；否则都是在噪声里比较。
4. **PPO 修完两个 bug 再重跑**（已完成并验证）：验收标准是 `val/ratio` 第一步 = 1.00x、第 0 步 `objective/kl`≈0、`top_p` 不再出现在覆盖警告里。
5. 评测统一用 512 token（触顶 0.76%），报告 parse/format/conditional/overall 四个数。

---

## 8. 复现命令

```bash
cd /ai/sjq/ms-swift-gsm8k
.venv/bin/python verify.py                       # 抽取器单测
.venv/bin/python prepare_next.py --source-dir assets/gsm8k --profile v2 \
  --calc strip --sft-size 4000 --instruction cot --out-dir data/v5_cot4
bash run_sft.sh sftE2 data/v5_cot4/sft.jsonl data/v5_cot4/sft_val.jsonl 2e-5 1 16 cot
bash len-ablation.sh                             # 长度消融（256/512/1024）
bash ppo-fix.sh                                  # PPO 两处修复 + 验证
.venv/bin/python metrics.py runs/base.test.jsonl --against runs/len/base.test.len512.jsonl
```

> 仓库里不包含模型权重、checkpoint 与预测文件（体积原因，`.gitignore` 已排除 `assets/`、`runs/`、`data/`）。四指标汇总数字存放在 `results/v3.json`，上表所有预测文件可用 README 里的命令重新生成。

产物：`runs/len/*.jsonl`（长度/提示消融）、`runs/sftE*`、`runs/rft/`、`runs/ppo-fixed.log`、`metrics.py`（四指标 + 配对 bootstrap）、`verify.py`（分层抽取）。

## 9. V4 执行结果（2026-12-08）

按 V4 方案执行完毕，逐项对照其验收标准：

| 验收项 | 方案要求 | 实际结果 | 判定 |
|---|---|---|---|
| P0 概率诊断 | 同权重下 ratio≈1、KL≈0 | 显式固定生成配置后 GRPO/PPO 首步 KL≈3e-4、ratio≈1；fp32 探针逐 token 误差 2e-6 | **通过** |
| P0 温度归因 | 先恢复上游温度逻辑 | 上游本来正确：`output.scores` 已含 `/T`，此前的补丁是双重缩放，已撤销 | **通过（且推翻了旧结论）** |
| P0 切分与泄漏 | 独立用途 ID 不重叠 | `split_manifest.json`，6473 覆盖 + 1000 隔离，成对不相交断言 | **通过** |
| M1 冻结协议 + Pass@K | 同一 prompt/greedy/预算 | dev 200 题 K=16：pass@1 77.94 / pass@4 93.95 / pass@8 96.57 / pass@16 98.00；全错 2%、全对 26%、混合 72% | **通过** |
| M2 SFT 对照 | S1/S2/S3/S4 | test：S1 62.47、S2/S3 70.74、S4 70.59；S4 格式率 67.6% 明显低于 S3 的 95.0% | **通过** |
| M2 相对 Base | 至少缩小退化 | 退化从 −8.87pp 缩到 −0.61pp（CI 跨 0） | **达成** |
| M3 GRPO | 相对 SFT 正收益 | 强起点 +0.23pp [−0.91,+1.29]，弱起点 −0.91pp [−2.20,+0.30]，零方差组 35%/26% | **未达成（如实记录）** |
| M4 RM | 75–80% 偏好准确率 | **61.4%**（265 训练对 / 70 验证对） | **未达成** |
| M5 PPO | 可完整跑通 + 真实正确率监控 | 32 步跑通，test 71.04%，相对 S3 +0.30pp [−0.99,+1.59] | **跑通，无显著收益** |
| M6 最终评测 | 锁定 checkpoint、配对 CI | `results/v4.json` 全部 ≥1319 题配对 bootstrap | **通过** |

三条与前三节结论相关的新事实：

1. **「后训练掉点」可以归因到数据而非算法。** 同一 3600 题、同一超参，S1（GSM8K 参考答案，平均 93 token）test 62.47，S3（自蒸馏，184 token）70.74，而 Base 71.34。自蒸馏把差距从 −8.87pp 收到 −0.61pp。
2. **保守口径改变了排序。** Base 宽松 71.34 但保守只有 50.4（大量"最后出现的数字"不是答案陈述）；S3 保守 70.2、PPO 70.6，相对 Base **+19.8pp**。所以"模型会不会做题"和"模型会不会交答案"必须分开报。
3. **GRPO/PPO 的无效不是起点强度问题。** 强起点（S3）与弱起点（S1）两次 GRPO 分别 +0.23pp 与 −0.91pp，CI 都跨 0；KL 稳定、ratio≈1、奖励分布正常，但 G=8 下 26–35% 的组奖励方差为 0（动态采样 30%）。共同原因是 1600 道 RL 题对 1.5B 已经"会做"（pass@1 约 78%），组内比较没有梯度信号。要看到收益需要更难的分布或更大的 G，而不是继续调超参——这一条与本仓库前三节的"模型太弱所以 RL 无效"是**不同的**失败模式，两者都已记录在案。

