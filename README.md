# ms-swift GSM8K 后训练实验

A two-GPU post-training study with Qwen2.5-1.5B-Instruct, LoRA SFT, GRPO reward and sampling ablations, and a short reward-model-based PPO run.

在两张 NVIDIA A800 80 GB 上，使用 ms-swift 完成 BF16 LoRA SFT、两轮 GRPO 消融、RM 训练和 16 次 PPO rollout 更新。仓库包含训练代码、可复现的切分与评测脚本，以及去标识的汇总指标。

## 实验一 · SFT、奖励消融与 PPO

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

```bash
python diagnostics/ppo_generation_defaults.py
```

## 上游

[ms-swift](https://github.com/modelscope/ms-swift) · [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [GSM8K](https://github.com/openai/grade-school-math) · [DAPO](https://arxiv.org/abs/2503.14476)
