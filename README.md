# MADLLM

[![CI](https://github.com/senyuLian/MADLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/senyuLian/MADLLM/actions/workflows/ci.yml)
[![Python 3.10–3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 4.57.6](https://img.shields.io/badge/Transformers-4.57.6-FFD21E)](https://huggingface.co/docs/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Research Roadmap: Jev 1.13](https://img.shields.io/badge/Research%20Roadmap-Jev%201.13-7C3AED)](https://docs.typesafe.ai/models)

**MADLLM（Multi-Agent Decision Large Language Model）** 是一个面向增强现实（AR）移动边缘计算场景的多智能体离线决策框架。它把多个 AR 用户的状态、目标回报和历史动作组织成全局交错序列，使用预训练语言模型预测离散资源配置动作，并支持 LoRA 参数高效微调。

本仓库包含 AR/MEC 仿真环境、轨迹转换工具、episode-aware 数据集、LLM 策略网络、训练/测试入口，以及覆盖数据管线、模型后端和检查点读写的回归测试。

> 本项目是研究原型。预训练模型和经验池未纳入 Git；完整运行前请先阅读[数据与模型准备](#数据与模型准备)和[已知限制](#已知限制)。

> [!IMPORTANT]
> **🚀 最新研究方向：Jev × MADLLM 混合决策框架**
>
> 截至 2026 年 9 月，TypeSafe AI 的最新稳定 System One 模型为 [`jev-1.13.0`](https://docs.typesafe.ai/models)（官方滚动别名为 `jev-latest`）。它不生成自由文本，而是针对同一状态并行回答 `Choice`、`Score` 和 `Noul` 三类问题，返回可直接被程序消费的类型化结果、概率与置信度。
>
> 本项目下一阶段将研究：用 **MADLLM 负责长时序、多智能体协同建模**，用 **Jev 负责快速、类型安全且带置信度的动作提议与风险判断**，再由确定性代码完成数值计算、约束检查和低置信度回退。**当前仓库尚未接入 Jev API，也尚无 Jev 对比实验结果；以下内容是可复现、可验收的开发路线，而不是已完成成果。**

## 🚀 Jev × MADLLM：方法介绍与研究路线

### 为什么将两种方法结合

| 组件 | 擅长解决的问题 | 在混合框架中的角色 |
| --- | --- | --- |
| **当前 MADLLM** | 基于 Return-to-Go、全局交错历史和 `pre_r` 的长时序多智能体动作建模 | 本地可训练的主策略；学习跨时间步、跨智能体的协作模式 |
| **Jev / System One** | 将经过整理的状态映射为封闭选项、语义评分或真假概率，并为结果提供不确定性信号 | 候选动作提议、QoS/SLA 风险判断和策略置信度估计 |
| **确定性控制层** | 精确算术、动作范围、资源约束、阈值与回退逻辑 | 保留最终控制权，避免让模型承担其不擅长的数值计算 |

Jev 不是现有 Hugging Face 策略骨干的直接替代品。官方文档明确指出 Jev 1.13 更适合语义判断而非精确数值计算，因此 AR 环境中的时延、带宽、QoS、公平性惩罚和 Reward-to-Go 仍由代码计算；Jev 只接收筛选后的结构化状态与语义分桶，负责真正需要模型判断的部分。这样既保留 MADLLM 的离线序列学习能力，也能研究 Jev 的类型化概率输出是否有助于实时决策和安全回退。

```mermaid
flowchart LR
    A[AR/MEC 数值观测] --> B[确定性特征计算与语义分桶]
    B --> C[当前 MADLLM<br/>长时序动作分布]
    B --> D[Jev System One<br/>Choice / Score / Noul]
    C --> E[置信度门控与策略仲裁]
    D --> E
    E --> F[动作 0-15 与安全回退]
    F --> G[AR/MEC 环境]
    G --> A
```

### 下一步如何使用 Jev

| 阶段 | 计划 | 可验收输出 |
| --- | --- | --- |
| **P1：策略适配器** | 新增可选 `JevPolicy`，把局部观测、全局统计、目标回报和 `pre_r` 转为精简 JSON state；通过 `Choice` 在 16 个离散动作中返回候选动作 | Mock API 单元测试、版本与时延日志；默认本地流程不依赖 API Key |
| **P2：并行风险判断** | 在同一请求中加入 QoS 违约风险 `Noul` 与拥塞等级 `Score`；代码负责全部精确计算和硬约束 | 类型化响应校验、超时/限流处理、可配置置信度阈值 |
| **P3：混合策略** | 高置信度时采用 Jev 候选，低置信度或 API 异常时回退到 MADLLM/安全动作；同时保留纯 MADLLM 与纯 Jev 基线 | 可重复的策略仲裁测试与失败注入测试 |
| **P4：对比实验** | 固定经验池、带宽轨迹和随机种子，先离线回放，再进行仿真闭环评估 | 团队奖励、平均 QoS、公平性标准差、P50/P95 决策时延、成本、Brier/ECE 校准误差和回退率 |
| **P5：知识迁移** | 探索把 Jev 的动作概率和不确定性作为教师信号或辅助特征，蒸馏到可本地部署的 MADLLM 策略中 | Jev 教师、蒸馏策略与原始策略的消融对比 |

相关资料：[TypeSafe Jev 官方介绍](https://typesafe.ai/blog/introducing-system-one-models-and-jev) · [System One 文档](https://docs.typesafe.ai/concepts/system-one) · [Jev 1.13 已知边界](https://docs.typesafe.ai/model-jaggedness/jev-1.13) · [OpenCode Zen 接入说明](https://opencode.ai/docs/en/zen/#jev)

## 零外部资产快速验证

安装依赖后，可在 CPU 上直接运行微型端到端演示，无需下载预训练模型或经验池：

```bash
python AR_MALLM/smoke_demo.py
```

该命令会用固定种子生成两段合成多智能体轨迹，依次执行经验池构建、episode-aware Reward-to-Go、微型 GPT-2 + LoRA 一轮训练和基于全局历史的在线贪心推理。成功时输出 `MADLLM smoke demo passed` 及本次运行摘要。它用于验证系统集成，不代表正式模型效果。

## 工作流程

```mermaid
flowchart LR
    A[多智能体轨迹 JSON] --> B[ExperiencePool]
    B --> C[Episode 边界与 Reward-to-Go]
    C --> D[24 维状态编码器]
    D --> E[LLM 策略骨干]
    E --> F[16 类动作预测]
    F --> G[AR/MEC 环境评估]
    H[目标回报 / Agent ID / pre_r] --> E
    I[LoRA 可选] --> E
```

训练路径采用离线监督学习：从已有策略轨迹中构造滑动窗口，以动作分类交叉熵训练策略。测试时，模型在仿真环境中按“时间步 → Agent ID”的顺序生成动作，并持续更新目标回报。

## 核心设计

### AR 资源分配环境

默认配置包含 5 个 AR 用户和 1 个共享 GPU 资源池。用户之间不直接通信，而是通过带宽和服务端处理资源形成协作与竞争关系。

| 项目 | 默认设置 | 说明 |
| --- | ---: | --- |
| 智能体数量 | 5 | 每个智能体对应一个 AR 用户 |
| 局部观测 | 24 维 | 6 个时延/QoS 标量 + 16 维上一动作 one-hot + 2 个带宽特征 |
| 动作空间 | 16 | 活跃用户动作 1–15 对应 3 档帧率 × 5 档压缩率；动作 0 保留给非活跃用户，策略采样时被屏蔽 |
| 帧率 | 15 / 30 / 60 FPS | 用户侧采样频率 |
| 压缩率 | 0.2 / 0.4 / 0.6 / 0.8 / 1.0 | 图像质量与传输开销的权衡 |
| 团队奖励 | `mean(QoS) - penalty × std(QoS)` | 同时考虑平均体验与用户公平性 |

### 结构化决策序列

启用 `pre_r` 时，每条智能体决策记录被编码为 13 个类型化令牌：

```text
[R_t, agent_id, pre_r,
 current_delay, current_upload,
 previous_delay, previous_upload,
 current_qos, previous_qos,
 previous_action_one_hot,
 current_bandwidth, previous_bandwidth,
 action_t]
```

- 时间步嵌入会加到各类型令牌上，不额外占用令牌位置。
- 训练时从 `action_t` 之前的隐藏状态预测当前动作，动作令牌用于后续决策的历史上下文。
- 多智能体记录按环境时间步全局交错；同一步中先决策的智能体对后续智能体可见。
- `--w` 表示保留的智能体决策记录数。模型还会按基座模型的上下文上限，在完整记录边界上截断历史。
- 设置 `--use-pre-r 0` 后移除 `pre_r` 令牌，每条记录使用 12 个令牌。

### `pre_r` 前缀贡献特征

对智能体 `i`，`pre_r` 使用**上一环境步**中智能体 `0..i` 的个体 QoS 计算：

```text
pre_r(i) = mean(qos[0:i+1]) - penalty × std(qos[0:i+1])
```

它是前缀团队得分，不是相邻前缀之差。使用上一环境步的信息，可避免把当前动作执行后才能得到的结果泄漏进策略输入。

### 数据一致性

当前数据管线会：

- 按 `(episode, step, agent_id)` 去重累积保存的轨迹文件；
- 在 episode 边界内构造滑动窗口和 Reward-to-Go；
- 对同一环境步内重复写入的团队奖励只累计一次，再广播给该步的智能体记录；
- 校验状态维度、动作范围、Agent ID、时间步顺序以及数值是否有限；
- 兼容缺少显式边界字段的旧版 `ExperiencePool` pickle。

## 当前支持的本地模型

模型通过本地 Hugging Face 目录加载。名称和规模别名由 `AR_MALLM/config.py` 定义：

| `--plm-type` | 可用 `--plm-size` | LoRA |
| --- | --- | --- |
| `gpt2` | `small`, `base`, `large`, `xl` | 支持 |
| `llama` | `3-8b-instruct`, `3-8b-base` | 支持 |
| `mistral` | `7b-v0.3`, `ministral-3-8b-base-2512` | 支持 |
| `qwen3` | `0.6b-base`, `1.7b-base`, `4b-base`, `8b-base`, `8b` (post-trained) | 支持 |
| `opt` | `xxs`, `xs`, `small`, `base`, `large` | 支持 |
| `t5-lm` | `small`, `base`, `large`, `xl` | 支持 |

`size` 标识模型规模/版本；模型文件保存在下方对应家族的模型名目录中。实际隐藏维度会从模型自身的 `config.json` 读取。Llama 的多卡切分入口为 `--device-out` 和 `--device-mid`。

> Jev 目前仅列在上方研究路线中，尚未成为可用的 `--plm-type`。计划中的接入方式是远程 System One 策略适配器与混合策略，而不是把 Jev 当作本地 Hugging Face/LoRA 权重加载。

## 数据与模型准备

### 1. 安装

推荐使用 Python 3.10 或 3.11。GPU 用户应先安装与驱动/CUDA 匹配的 PyTorch，再安装项目依赖。

```bash
git clone https://github.com/senyuLian/MADLLM.git
cd MADLLM

python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

如需运行测试，再安装开发依赖：

```bash
pip install -r requirements-dev.txt
```

旧版 TensorFlow A3C 基线的依赖被单独放在 `requirements-baseline.txt`。建议为它创建 Python 3.8–3.10 的独立环境，不要与主训练环境混装。

### 2. 准备本地预训练模型

将 Hugging Face 格式的模型放到以下目录结构中：

```text
downloaded_plms/
├── gpt2/
│   └── small/
├── llama/
│   ├── llama-3-8b-instruct/
│   └── llama-3-8b-base/
├── mistral/
│   ├── mistral-7b-v0.3/
│   └── ministral-3-8b-base-2512/
├── qwen3/
│   ├── qwen3-0.6b-base/
│   ├── qwen3-1.7b-base/
│   ├── qwen3-4b-base/
│   ├── qwen3-8b-base/
│   └── qwen3-8b/
├── opt/
│   └── xxs/
└── t5-lm/
    └── small/
```

例如，`--plm-type qwen3 --plm-size 1.7b-base` 会读取 `downloaded_plms/qwen3/qwen3-1.7b-base/`。目录中至少需要对应模型的 Hugging Face 配置、权重和 tokenizer 文件。

### 3. 准备经验池

后续命令均从 `AR_MALLM/` 目录运行：

```bash
cd AR_MALLM
python make_exp_pool.py --input-pattern "path/to/training_data*.json" --output "artifacts/exp_pools/exp_pool.pkl" --penalty 0.5
```

轨迹记录的核心字段如下：

| 字段 | 必需 | 说明 |
| --- | :---: | --- |
| `agent_id` | 是 | 从 0 开始的智能体编号 |
| `obs` | 是 | 长度为 24 的局部观测 |
| `agent_action` | 是 | `[0, 15]` 范围内的离散动作 |
| `reward` | 是 | 当前环境步的团队奖励；同一步各智能体应一致 |
| `episode`, `step` | 推荐 | 用于去重、episode 边界和环境步级 RTG |
| `agent_reward` | 推荐 | 缺少 `pre_r` 时，用于重建上一环境步的前缀得分 |
| `pre_r` | 否 | 已提供时直接使用，否则由转换脚本重建 |
| `agent_active` | 否 | 缺省为 `true` |

如需为多客户端联合策略重建时刻级数据集，可从 `AR_MALLM/` 运行：

```bash
python make_exp_pool.py --joint
```

默认读取 `artifacts/exp_pools/training_data_2000episodes_high_qos_p0.json`，输出到独立文件 `artifacts/exp_pools/training_data_2000episodes_high_qos_p0_joint.pkl`，不会覆盖旧经验池。联合数据按 episode 保存 90 个环境时刻，每个时刻包含五客户端的 `states[5, 24]`、`actions[5]`、活跃掩码、强制初始化动作掩码、团队奖励和客户端奖励；**不包含或重建 `pre_r`**。活跃客户端的初始动作有两步被旧采集逻辑强制设为配置值，因此这两步会从 `policy_mask` 中排除。已有输出文件时需显式传 `--overwrite` 才会替换。

联合模式下，每个时间步先把全部客户端观测送入同一 PLM 序列，再由五个并行动作头分别预测客户端动作（logits 为 `[batch, time, 5, 16]`）；不会把 `16^5` 个动作组合当成一个类别。训练按环境步计算团队奖励 RTG，并只对活跃且非强制的客户端动作计算交叉熵。仿真时每个环境步调用一次联合策略，非活跃客户端动作置 0，新到达客户端仍执行数据采集中的两步强制初始化动作。

也可以下载原项目提供的预构建经验池：[`AR_exp_pool_coma_90_0std_dta_2000.pkl`](https://pan.quark.cn/s/83d038fdc923)（提取码：`zXFN`），并放到默认位置：

```text
AR_MALLM/artifacts/exp_pools/AR_exp_pool_coma_90_0std_dta_2000.pkl
```

> `pickle` 可以执行任意代码，只加载你信任来源的经验池文件。

## 训练与测试

串行和联合模型的训练期评估、独立测试与泛化评估默认采用贪心动作，即在可用动作中选择得分最高的一项。训练时按贪心评估的综合分（总 QoS − `penalty` × 客户端累计 QoS 标准差）保存最佳检查点。复现采样评估时可传入 `--no-eval-greedy`，或在本次运行的实验 JSON 中设置 `"eval_greedy": false`。加载训练快照后的动作选择方式由本次评估的配置决定。

### 训练

下面的示例使用 GPT-2 Small 和 LoRA，适合先验证完整流程：

```bash
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --device cuda:0 --num-epochs 10 --grad-accum-steps 32
```

Llama 示例：

```bash
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type llama --plm-size 3-8b-instruct --rank 128 --device cuda:0 --num-epochs 10 --grad-accum-steps 32
```

联合策略的 Llama 3 8B Instruct 训练与评估示例（默认读取上面生成的联合数据集；联合模型自动关闭 `pre_r`，并写入独立的 `_joint` 实验目录）：

```bash
python run_plm.py --joint --adapt --plm-type llama --plm-size 3-8b-instruct --rank 128 --device cuda:0 --num-epochs 10 --grad-accum-steps 32 --penalty 0.0
python run_plm.py --joint --test --plm-type llama --plm-size 3-8b-instruct --rank 128 --device cuda:0 --num-epochs 10 --penalty 0.0
```

对 `p0` 数据集进行对照时，训练评估的环境 `--penalty` 也应设为 `0.0`；该参数影响仿真环境的奖励/公平性指标，不会重写离线数据中的奖励。

Qwen3 1.7B Base 示例（单卡 LoRA）：

```bash
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type qwen3 --plm-size 1.7b-base --rank 8 --device cuda:0 --num-epochs 10 --grad-accum-steps 32
```

Qwen3 4B Base 示例（单卡 LoRA）：

```bash
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/training_data_2000episodes_high_qos_p0.pkl --plm-type qwen3 --plm-size 4b-base --rank 8 --device cuda:0 --num-epochs 10 --grad-accum-steps 32 --penalty 0.0
```

训练日志和检查点会写入 `AR_MALLM/data/ft_plms/<模型>/<数据集>_ss-<采样步长>/<实验参数>/`；
未指定采样步长时目录名使用 `ss-all`，实际采样步长等于上下文窗口 `w`。实验目录名包含 LoRA/full、窗口、gamma、状态维度、学习率、warmup、轮数、seed、return scale、penalty 和 `pre_r` 设置。
独立测试结果写入 `AR_MALLM/artifacts/results/<数据集>_ss-<采样步长>/<实验参数>/` 下。贪心评估默认使用该运行目录下的 `greedy/`，也可用 `--result-dir` 指定输出目录。设置 `--rank -1` 使用全参数微调。正整数启用对应秩的 LoRA。

### 实验配置文件

可以从 `AR_MALLM/experiments/llama_lora.json` 开始，为每组实验保存一份 JSON。JSON 键名对应命令行参数，例如 `grad_accum_steps` 对应 `--grad-accum-steps`。参数优先级从高到低为显式命令行参数、实验 JSON、内置默认值。JSON 内的路径相对于该 JSON 所在目录，命令行里的路径相对于当前工作目录。

`env_config` 指定用户到达、带宽、公平性惩罚和评估步数等场景配置。只修改 `penalty` 时，可在实验 JSON 或命令行填写覆盖值。已有经验池里的奖励和 `pre_r` 保留生成时的数值，需要改变离线数据口径时用 `make_exp_pool.py --penalty` 重新生成。

在仓库根目录运行以下命令。

```bash
python AR_MALLM/run_plm.py --config AR_MALLM/experiments/llama_lora.json --print-config
python AR_MALLM/run_plm.py --config AR_MALLM/experiments/llama_lora.json --adapt --test --device cuda:0
```

`--print-config` 在加载模型和经验池前显示最终参数、实际采样步长和输出路径。使用配置文件时，程序在实验目录下增加 `cfg-…` 运行子目录。训练与测试使用同一配置可定位同一次训练。重复训练时用新的 `--run-id` 区分两次运行，指定自定义运行名后在独立测试中使用同一个运行名。

训练目录保存 `resolved_config.json`，评估目录保存 `resolved_eval_config.json`。两份快照记录生效参数、场景、经验池统计和 Git 版本，评估快照还记录实际加载的检查点。用新配置评估旧检查点或更换评估参数时，可以通过 `--model-dir` 显式指向对应的权重目录。

### 测试

测试时需使用与训练一致的基座模型、LoRA rank、经验池及结构参数：

```bash
python run_plm.py --test --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --model-dir "data/ft_plms/.../early_stop_-1_checkpoint/9" --device cuda:0
```

也可在一次调用中使用 `--adapt --test`。未传 `--model-dir` 时，程序会在当前参数对应的实验目录中依次查找 best model 和最新的数字编号检查点。测试结果、`evaluation_metrics.json` 汇总指标及传统仿真结果统一写入 `AR_MALLM/artifacts/results/`；传统仿真结果按版本保存在 `legacy/<version_id>/`。

`pre_r` 消融有两种方式：

```bash
# 训练一个不包含 pre_r 令牌的模型
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --use-pre-r 0 --device cuda:0

# 保持模型结构不变，仅在评估时把 pre_r 替换为常量
python run_plm.py --test --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --model-dir "path/to/checkpoint" --ablate-pre-r --pre-r-constant 0 --device cuda:0
```

### 冻结检查点的泛化实验

从仓库根目录运行。将 `path/to/run` 换成训练目录，保留其中的 `resolved_config.json` 和完整检查点，并在 `downloaded_plms/` 放好对应的基座模型。评估会从快照读取模型结构、训练场景、回报范围和初始目标回报，无需原始经验池。默认选择该目录下的最佳检查点，也可以用 `--model-dir` 指定某个 epoch 的权重。

```bash
python AR_MALLM/run_plm.py --test --train-snapshot path/to/run/resolved_config.json --eval-clients 7 --eval-horizon 180 --seed 100003 --device cuda:0 --result-dir AR_MALLM/artifacts/results/clients7_180s
```

`--eval-clients`、`--eval-horizon` 和 `--eval-bs` 各自接受一个或多个整数。指定任一维度时，其余维度沿用训练值，多个列表按笛卡尔积组合。每秒决策一次。默认每个场景使用基线的 6 个种子 `100003` 到 `100008`。用 `--eval-seeds` 指定一组种子，或用 `--seed` 指定单个种子。提供 `--eval-seeds` 时优先使用该列表。

只指定 `--train-snapshot` 时，程序按基线分别改变客户端数和任务时长，共用训练场景作为参照。对 5 客户端、90 秒的训练场景，默认得到 7 个场景、42 局。指定 `--model-dir` 时，程序也会在检查点的上一级和上两级目录查找 `resolved_config.json`。

基站数量实验使用带基站策略的检查点（`BS_alg=rl`）。以下命令固定训练时的客户端数和任务时长，在 1、2、3 个基站上分别使用 6 个种子，共 18 局。启发式模式（`new_heur_inter`）固定为 1 座物理基站。

```bash
python AR_MALLM/run_plm.py --test --train-snapshot path/to/run/resolved_config.json --eval-bs 1 2 3 --device cuda:0 --result-dir AR_MALLM/artifacts/results/generalization_bs
```

预设 [generalization.json](AR_MALLM/experiments/generalization.json) 组合了 4 种客户端数、4 种时长和 6 个种子。第一条命令只预览配置，第二条命令加载一次权重，运行 96 次独立评估。对基站策略再指定 `--eval-bs 1 2 3` 时共 288 局。

```bash
python AR_MALLM/run_plm.py --config AR_MALLM/experiments/generalization.json --train-snapshot path/to/run/resolved_config.json --print-config
python AR_MALLM/run_plm.py --test --config AR_MALLM/experiments/generalization.json --train-snapshot path/to/run/resolved_config.json --device cuda:0 --result-dir AR_MALLM/artifacts/results/generalization_p0
```

以 5 客户端、90 秒训练场景为例，评估时保留原始决策间隔、每个客户端的本地观测和动作空间。

- 对于任务长度 `T`，最后一个客户端的到达时间为 `A = round(40 × T / 90)` 秒。各客户端均匀分布在 `0–A` 秒，按秒取整，每人活跃 `T − A` 秒。单客户端在第 0 秒到达。
- 当客户端数 `N > 5` 时，将编号 `i` 的嵌入输入映射为 `4 × i / (N − 1)`。环境、动作掩码和串行策略的 `pre_r` 使用真实编号。
- 位置嵌入索引为 `round(89 × t / (T − 1))`，单步任务取 0。检查点按原有尺寸加载。目标回报初值沿用训练设置，`gamma=1` 时每次扣减已结算的归一化奖励乘以 `90 / T`。
- 客户端按请求完成时间统计最近两个 1 秒窗口的延迟和 QoS。调度后仍在处理的请求到实际完成时才进入观测。使用 `--no-eval-greedy` 进行基站策略评估时，客户端和基站分别使用独立的采样随机数流。
- 多基站共享一个请求队列，每站控制一块 GPU，共用基站观测编码器和动作头。训练时只有一站时，所有评估基站共享这一身份。训练时有多站时，评估站点按顺序沿用训练身份，超过训练数量时在训练身份区间内线性插值。

单次评估直接写入指定的 `--result-dir`。批量评估按 `clients_<N>_horizon_<T>/seed_<seed>/` 保存结果。基站数偏离训练基准时，场景目录名包含 `_bs_<B>`，例如 `clients_5_bs_2_horizon_90`。

每局的 `actions` 矩阵按决策步排列，列顺序为客户端、基站。`base_station_actions.json` 按基站编号和决策步记录基站动作。`resolved_eval_config.json` 中的 `agent_id_features` 记录各智能体的实际嵌入输入。逐步团队奖励和评估指标分别保存在 `team_rewards` 和 `evaluation_metrics.json`。

根目录的 `generalization_summary.csv` 给出每个场景的跨种子均值和标准差，并包含 `bs_num` 列。包含训练场景时，表中还会计算相对 `(训练客户端数, 训练时长, 训练物理基站数)` 的指标差值和 QoS 变化百分比。

| 指标 | 计算方式 |
| --- | --- |
| `qos_per_active_client_second` | 各决策步的客户端 QoS 总和除以所有客户端的活跃秒数之和 |
| `mean_team_reward` | 原始团队奖励总和除以实际决策步数 |
| `user_qos_std_per_active_second` | 先计算每个客户端的每活跃秒 QoS，再取客户端间的标准差 |

### 基站智能体训练与评估

训练和评估时传入 `--bs-agent`，或在场景配置中设置 `AR_env_config.BS_alg` 为 `rl`。默认场景会把一个基站加入为第六个智能体（`AR_env_config.bs_num` 默认为 1，可在配置中增加基站智能体数量）。它与客户端共用语言模型骨干，使用独立的观测编码器和动作头；多个基站共享同一套基站编码器和动作头。基站动作 `0` 为暂停自动调度，`1–14` 为批大小和业务推理模型的组合。基站的无操作记录会参与训练。

以下命令从仓库根目录运行。第一条命令使用基站启发式调度，并从客户端可用动作中均匀采样，用于生成训练起步数据。第二条命令训练一轮，加载保存的检查点并开展整局仿真评估。

```bash
python AR_MALLM/make_exp_pool.py --bs-agent --joint --collect-episodes 20
python AR_MALLM/run_plm.py --bs-agent --joint --adapt --test --plm-type gpt2 --plm-size small --rank 8 --w 8 --num-epochs 1
```

两个命令都省略 `--joint` 可走串行策略。已有包含基站动作的 JSON 轨迹时，可用 `--input-pattern` 指定轨迹文件。采集、训练和评估使用同一场景配置及公平性惩罚。单独评估时沿用训练参数，把 `--adapt --test` 换成 `--test`。评估目录中的 `evaluation_metrics.json` 会记录团队奖励，`base_station_actions.json` 会记录逐步实际执行的基站动作。

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--config` | 无 | 读取实验 JSON |
| `--env-config` | `config.json` | 选择 AR 场景配置 |
| `--print-config` | 关闭 | 查看生效参数和输出路径 |
| `--bs-agent` | 由场景配置决定 | 将基站加入训练和评估 |
| `--joint` | 关闭 | 使用每环境时刻并行预测智能体动作的联合策略 |
| `--exp-pool-path` | 随策略模式选择 | 指定串行经验池或联合数据集路径 |
| `--run-id` | 使用实验 JSON 时自动生成 | 指定运行子目录名称 |
| `--plm-type` | `gpt2` | 模型家族 |
| `--plm-size` | `base` | 模型规模/版本 |
| `--rank` | `-1` | `-1` 为全参数微调，正整数为 LoRA rank |
| `--w` | `20` | 滑动窗口长度；联合模式下按环境时刻计数 |
| `--gamma` | `1.0` | Reward-to-Go 折扣因子 |
| `--scale` | `1000` | 训练回报缩放系数 |
| `--target-return-scale` | `1.0` | 测试初始目标回报相对数据集最大 RTG 的倍数 |
| `--penalty` | 场景配置值（默认场景为 `0.5`） | 覆盖公平性标准差惩罚系数 |
| `--eval-greedy` | 开启 | 训练期评估和测试均选取得分最高的可用动作 |
| `--eval-bs` | 训练基站数（启发式为 1） | 冻结评估时变化的基站数量列表 |
| `--use-pre-r` | `1` | 串行模式是否输入 `pre_r`；联合模式始终关闭 |
| `--num-epochs` | `80` | 训练轮数 |
| `--batch-size` | `1` | 每批训练窗口数；串行模式固定为 `1`，联合模式支持批处理 |
| `--grad-accum-steps` | `32` | 梯度累积步数 |
| `--grad-norm-clip` | `0.25` | 梯度范数裁剪阈值 |
| `--device` | 自动检测 | 有 CUDA 时默认为 `cuda:0`，否则为 `cpu` |

完整参数请运行：

```bash
python run_plm.py --help
python make_exp_pool.py --help
```

## 验证

```bash
# 在仓库根目录执行
python -m pytest -q
python -m compileall -q AR_MALLM
python AR_MALLM/smoke_demo.py
```

同一组检查会由 [GitHub Actions](https://github.com/senyuLian/MADLLM/actions/workflows/ci.yml) 在 Python 3.10 和 3.11 的 CPU 环境中自动执行。

测试覆盖以下关键路径：

- episode 边界、轨迹去重、`pre_r` 重建和环境步级 Reward-to-Go；
- 全局交错推理历史与初始强制动作；
- GPT-2、Llama、Mistral、OPT、T5-LM 后端前向/反向；
- LoRA 与全量检查点的保存、加载和时间步嵌入兼容。

## 项目结构

```text
MADLLM/
├── .github/workflows/ci.yml      # Python 3.10/3.11 持续集成
├── LICENSE                       # MIT License
├── README.md
├── requirements.txt              # 主训练环境
├── requirements-dev.txt          # pytest 等开发依赖
├── requirements-baseline.txt     # 可选的旧版 TensorFlow 基线
├── pytest.ini
└── AR_MALLM/
    ├── config.json               # AR 环境与传统 RL 配置
    ├── config.py                 # LLM 训练默认值和路径
    ├── make_exp_pool.py          # JSON 轨迹 → ExperiencePool 或联合时刻数据集
    ├── run_plm.py                # 训练/测试统一入口
    ├── smoke_demo.py             # 无外部资产的 CPU 端到端演示
    ├── AR_env/                   # AR/MEC 仿真环境与轨迹采集
    ├── baseline_special/         # A3C 等传统基线
    ├── plm_special/
    │   ├── data/                 # 经验池和 episode-aware 数据集
    │   ├── models/               # 策略、状态编码器和五类 PLM 后端
    │   ├── evaluate.py
    │   ├── test.py
    │   └── trainer.py
    └── tests/                    # 回归测试
```

## 已知限制

- 仓库未包含原 COMA 数据采集所依赖的 `agents_controller.py` / `BasicMAC`。因此目前可以转换已有 `training_data*.json` 或使用预构建经验池，但无法仅凭本仓库完整重跑 COMA 采集阶段。
- 预训练模型、经验池和训练检查点体积较大，均需单独准备。
- Llama/Mistral 等 7B 级模型通常需要高显存 GPU；CPU 更适合运行测试和小模型冒烟验证。
- 本仓库面向科研复现，不应直接用于生产资源调度。

## 实验结果说明

测试入口会输出：总团队奖励、所有用户 QoS 总和、用户 QoS 标准差以及分阶段统计。比较不同方法时，请固定经验池、带宽轨迹、随机种子、`penalty` 和用户到达配置，并同时报告 QoS（越高越好）与标准差（越低越公平）。

为避免混淆不同实验设置，本 README 不混用历史文档中口径不同的结果数字；正式论文或答辩材料应引用对应实验日志及配置快照。

## 反馈

欢迎提交 Issue 或 Pull Request。联系邮箱：`752384946@qq.com`。

本项目采用 [MIT License](LICENSE)。
