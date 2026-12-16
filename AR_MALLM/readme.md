# AR_MALLM 源码目录

完整的项目介绍、环境安装、模型目录、数据格式和实验命令请阅读仓库根目录的 [`README.md`](../README.md)。本文件只保留从源码目录运行时最常用的命令，避免两份文档长期出现参数或实验口径不一致。

## 快速运行

以下命令均在 `AR_MALLM/` 中执行。

```bash
# 无需模型和数据，先验证完整训练路径
python smoke_demo.py

# 将已有 JSON 轨迹转换为经验池
python make_exp_pool.py --input-pattern "path/to/training_data*.json" --output "artifacts/exp_pools/exp_pool.pkl"

# 使用 GPT-2 Small + LoRA 训练
python run_plm.py --adapt --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --device cuda:0 --num-epochs 10

# 加载指定检查点测试
python run_plm.py --test --exp-pool-path artifacts/exp_pools/exp_pool.pkl --plm-type gpt2 --plm-size small --rank 8 --model-dir "data/ft_plms/.../early_stop_-1_checkpoint/9" --device cuda:0
```

本地模型路径按模型家族和配置中的模型目录名解析：

```text
../downloaded_plms/<plm-type>/<model-name-and-size>/
```

默认经验池路径为：

```text
artifacts/exp_pools/AR_exp_pool_coma_90_0std_dta_2000.pkl
```

## 入口说明

| 文件 | 用途 |
| --- | --- |
| `run_plm.py` | LLM 策略训练与环境测试 |
| `smoke_demo.py` | 合成数据 + 微型 GPT-2/LoRA 的 CPU 端到端演示 |
| `make_exp_pool.py` | JSON 轨迹去重、补全 `pre_r` 并生成经验池 |
| `config.py` | 训练默认值、模型别名和输出路径 |
| `config.json` | AR 环境、动作空间和传统 RL 配置 |
| `plm_special/` | 数据集、策略网络、模型后端和训练器 |
| `AR_env/` | AR/MEC 仿真环境与轨迹采集代码 |
| `tests/` | 数据、模型、检查点和消融回归测试 |

## 当前限制

原 COMA 采集入口依赖未随仓库发布的 `agents_controller.py` / `BasicMAC`。缺少该模块时，请使用已有轨迹或预构建经验池；详见根目录 README 的“已知限制”。
