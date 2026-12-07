# ms-swift GSM8K 后训练实验

A two-GPU post-training study with Qwen2.5-1.5B-Instruct, LoRA SFT, GRPO reward and sampling ablations, and a short reward-model-based PPO run.

在两张 NVIDIA A800 80 GB 上，使用 ms-swift 完成 BF16 LoRA SFT、两轮 GRPO 消融、RM 训练和 16 次 PPO rollout 更新。仓库包含训练代码、可复现的切分与评测脚本，以及去标识的汇总指标。

## 更新（2026-12-07）：评测口径复核，实验一的结论已被修正

后续复核（[REVIEW.md](REVIEW.md)）发现：`verify.py` 的答案抽取漏掉了大量 prose 结论（`The answer is 42 apples.`、`<answer>$221</answer>`、`\boxed{}` 不在末行等），把 base 系统性地低估了 22 个百分点。用统一抽取口径重算后：

| 模型 | 宽松口径（最后一个数值） | 保守口径（必须明确给出答案） | 格式合规 |
| --- | ---: | ---: | ---: |
| Base @256 | 55.34% | 39.35% | 29.7% |
| Base @512 | 61.41% | 44.43% | 31.4% |
| Base @512 逐步推理 | **67.10%** | 53.75% | 24.9% |
| SFT 1600（实验一） | 51.18% | 51.02% | 98.0% |
| SFT 4000 | 51.78% | 51.71% | 99.4% |
| **RFT（自蒸馏长 CoT）** | **63.31%** | **61.64%** | 94.9% |
| GRPO numeric / shaped / PPO | 50.42 / 50.57 / 50.04% | ≈50% | ≈98% |

也就是说：**原来标题里的「SFT +17.59 pp」是评测器与格式约束的产物**；在统一口径下 SFT 比 base 低 10.24 pp（配对区间 [−13.34, −7.28]），GRPO/PPO 又在 SFT 基础上继续掉。真正的瓶颈是 SFT 目标只有 93 token（GSM8K 参考答案），模型学会「少想」。用 base 自己答对的 1251 条长 CoT 重新 SFT（RFT），test 回到 63.31%（+12.13 pp，区间 [+9.17, +14.94]）。

机器可读结果见 [results/v3.json](results/v3.json)，完整证据、脚本与复现命令见 [REVIEW.md](REVIEW.md)。

## 实验一 · SFT、奖励消融与 PPO

> 下表的数值使用当时的旧抽取口径，用于记录实验一本身；跨模型可比的口径以「更新」一节和 REVIEW.md 为准。

两组 GRPO 从同一个 SFT checkpoint 开始，各训练 80 步。基线用末尾数值正确性作为奖励。改造组对「答案正确且严格符合单一末行标签」加 0.10 分，对重复答案标签扣 0.25 分。RM 使用模型同题采样生成的 329 组训练偏好对和 78 组验证偏好对。PPO 从 SFT 初始化 policy 和 reference，并使用训练好的 RM。

| 模型 | GSM8K 官方测试集数值准确率（1,319 题） |
| --- | ---: |
| 原始 Qwen2.5-1.5B-Instruct | 33.36% |
| LoRA SFT | 50.95% |
| GRPO 数值奖励 | 50.27% |
| GRPO 奖励改造 | 50.49% |
| 短程 PPO | 49.73% |

GRPO 奖励改造相对 GRPO 基线的差值为 **+0.23 pp**，逐题配对 bootstrap 95% 区间为 **[−0.99, +1.52] pp**。PPO 相对 SFT 的差值为 **−1.21 pp**，对应区间为 **[−2.73, +0.30] pp**。

原始模型有 621 道题未被该评测口径提取出数值，SFT 后为 22 道。因此基线到 SFT 的分数差同时反映输出格式适配和答题表现。 [实验一机器可读结果](results/v1.json)

## 实验二 · 动态采样消融

两组从相同 SFT 权重开始，都使用数值正确性奖励、每题 4 条 rollout、160 次优化更新。两张卡各运行一组，每卡训练 microbatch 为 16，生成批为 32。动态组启用 `--dynamic_sample true --max_resample_times 2`。1,000 题留出集取自 GSM8K 原始训练划分中未进入任何本项目训练或调参切分的题目。

| 配置 | 留出集数值准确率 | 生成并打分的回复 | 训练耗时 | 进入训练的零方差组比例 |
| --- | ---: | ---: | ---: | ---: |
| SFT | 63.7% | — | — | — |
| GRPO 普通采样 | 63.0% | 2,560 | 15 分 01 秒 | 50.16% |
| GRPO 动态采样 | 63.7% | 6,080 | 32 分 19 秒 | 22.03% |

动态采样相对普通采样的差值为 **+0.70 pp**，逐题配对 bootstrap 95% 区间为 **[−0.90, +2.30] pp**。相对 SFT 的差值为 **0.00 pp [−1.60, +1.70]**。动态采样增加了有效奖励组，也增加了约 2.38 倍的 rollout 开销。本轮只运行了一个训练种子，区间反映评测题目抽样变化。 [实验二机器可读结果](results/v2.json)

## 实验三 · 复核：统一口径、SFT 配方与 PPO 缺陷

复核工作分四块，全部在单卡 A800 上完成，代码与数据切分都在本仓库：

**1. 答案抽取（`verify.py`）** 改为五层降级：`<answer>` → `\boxed{}` → `The answer is` → 等式结尾 → 全文最后一个数值，前四层记为保守口径，五层全开为宽松口径（与 lm-eval `flexible-extract`、Qwen2.5-Math parser 一致）。基线的 621 道「解析失败」里有 290 道（46.7%）其实答对。

**2. 四指标评测（`metrics.py`）** 同时报告 Parse Rate、Format Accuracy、Conditional Accuracy、Overall Accuracy，并给出逐题配对 bootstrap 区间，避免「条件准确率」的样本选择偏差被当成模型能力。

**3. SFT 配方（`prepare_next.py` + `run_sft.sh`）** 补齐 `--val_dataset`（273 条真实验证集）、扩到 4000/5000 条。实测数据量不是主因：1600 → 4000 只有 +0.61 pp（区间 [−1.74, +3.03]）。也用实验证伪了「保留 `<<...>>` 算式」的建议——GSM8K 里 99.36%（23,565/23,716）的标注紧跟在 `=`/`$` 后，去掉标记后算式仍在，强行恢复会产生 `48/2 = 48/2=24` 的重复，实测 48.82%，更差。

**4. 自蒸馏长 CoT（`gen_rft.py`）** 用 base 在 1600 道 SFT 题上生成、筛出答对的 1251 条（78%），补上 `<answer>` 标签作为目标，1 epoch 即到 63.31%。

**5. PPO 的两个缺陷（`ppo-fix.sh`，结论已更正）** 一是 `top_p=1.0` 被模型自带 `generation_config` 覆盖成 0.9（日志有 transformers 警告）；二是 Qwen 的 `generation_config` 携带 `repetition_penalty=1.1`，该惩罚在采样时生效、在 reference/new 的 teacher-forced 前向里不生效。两者叠加造成第 0 步 `val/ratio = 0.984`、`objective/kl = 3.19`（policy≡ref 时本应为 0）。

早期版本把第二个缺陷归因于「old-log-prob 未除以温度」，**这个归因是错的，已撤销**：transformers 4.57.6 的 `generation/utils.py:2810` 保存的是过完 logits processors/warpers 之后的 `next_token_scores`，温度已经乘过一次，再除一次是双重缩放。fp32 单序列探针（`diagnostics/ppo_logprob_probe.py`）实测：`rep_pen=1.0` 时存储的 scores 与 `raw/T` 的逐 token log-prob 差 **2e-6**，与 `raw` 差 0.041；把 `rep_pen` 设回 1.1 则两者都偏 0.17–0.18。正确修法是显式固定生成配置（`top_p=1.0 / top_k=0 / repetition_penalty=1.0`）并记录生效值，而不是修改 TRL 源码。

```bash
python verify.py                                   # 抽取器单测
python prepare_next.py --source-dir assets/gsm8k --profile v2 \
  --calc strip --sft-size 4000 --instruction cot --out-dir data/v5_cot4
bash run_sft.sh sft data/v5_cot4/sft.jsonl data/v5_cot4/sft_val.jsonl 2e-5 1 16 cot
python gen_rft.py data/v5_cot4/sft.jsonl data/rft/sft.jsonl assets/Qwen2.5-1.5B-Instruct 1600 512 16
bash run_sft.sh sftR data/rft/sft.jsonl data/rft/sft_val.jsonl 2e-5 1 16 cot
bash len-ablation.sh                               # 256 / 512 / 1024 长度消融
bash ppo-fix.sh                                    # PPO 两处修复 + 验证
python metrics.py runs/base.test.jsonl runs/sft.test.jsonl runs/sftR.test.jsonl
```

## 复现

实验环境为 Linux、Python 3.11、PyTorch 2.9.0+cu128。下面的主流程默认使用 GPU 0 和 GPU 1。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python verify.py

mkdir -p assets/gsm8k
for split in train test; do
  curl -fL --retry 3 \
    "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/$split.jsonl" \
    -o "assets/gsm8k/$split.jsonl"
done
python prepare.py --source-dir assets/gsm8k --seed 42
```

默认从 Hugging Face 加载 `Qwen/Qwen2.5-1.5B-Instruct`。已有本地权重时，先将 `BASE_MODEL` 设为本地模型目录的绝对路径。

```bash
bash run.sh sft
bash run.sh merge
bash run.sh grpo numeric 80
bash run.sh grpo shaped 80

bash run.sh mine
bash run.sh rm
python -m pip install deepspeed==0.17.6
bash run.sh ppo ppo-smoke
bash run.sh ppo

for model in base sft grpo-numeric grpo-shaped ppo; do
  bash run.sh eval "$model" test
done
python compare.py runs/grpo-numeric.test.jsonl runs/grpo-shaped.test.jsonl
python compare.py runs/sft.test.jsonl runs/ppo.test.jsonl
```

已生成 PPO checkpoint 后，可以用下面的命令将测试题按批次切给两张卡。每卡独立批量解码，最终按原题序合并并检查 ID。请使用一个新的输出路径。

```bash
python parallel_eval.py --input data/test.jsonl --model runs/ppo/last \
  --output runs/ppo.test.parallel.jsonl --gpus 0,1 --batch 16
```

完成 SFT 和合并后，可独立运行实验二。脚本先做 8 步预跑，再自动进入正式对照和双卡评测，最后写出 `grpo-v2/summary.json`。

```bash
bash grpo-v2/run.sh
```

## PPO 采样诊断

实跑首轮 PPO 的 `objective/kl` 为 3.19。日志记录了生成时模型默认 `top_p=0.9` 覆盖请求参数的行为。仓库中的 CPU 小模型诊断复现了这个机制，并验证了 `use_model_defaults=False` 对同模型 log probability 差异的影响。实验一表里的 PPO 数字是原始配置的实测值。 [诊断脚本](diagnostics/ppo_generation_defaults.py)

复核阶段又定位到第二个独立缺陷：模型 `generation_config` 自带的 `repetition_penalty=1.1` 只在采样路径生效。两者的修复与探针证据见 [实验三](#实验三--复核统一口径sft-配方与-ppo-缺陷) 与 `diagnostics/ppo_logprob_probe.py`。注意 `repetition_penalty` 同样泄漏进了本项目此前**所有**评测，`generate.py` 现已强制显式设置并把生效配置写进每条记录。

```bash
python diagnostics/ppo_generation_defaults.py
```

## 上游

[ms-swift](https://github.com/modelscope/ms-swift) · [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [GSM8K](https://github.com/openai/grade-school-math) · [DAPO](https://arxiv.org/abs/2503.14476)
