# DPO 训练项目

基于 Phil Schmid 成功实现的现代化直接偏好优化（DPO）训练。本项目支持使用偏好数据对语言模型进行对齐，支持 LoRA 和全量微调两种方式，集成 Accelerate 和 DeepSpeed ZeRO-3 分布式训练。

## 特性

- 🚀 使用 TRL 库的现代化 DPO 训练
- 🔧 支持 LoRA 和 QLoRA 高效训练
- 🎯 支持多种数据集格式（Anthropic HH-RLHF、UltraFeedback 等）
- 💾 支持 4-bit 量化节省显存
- ⚡ 集成 Flash Attention 2
- 📊 TensorBoard 日志记录
- 🔄 自动数据集预处理和格式化
- 🌐 Accelerate + DeepSpeed ZeRO-3 分布式训练
- 📝 内置配置文件，开箱即用

## 系统要求

- Python 3.10+
- 支持 CUDA 的 GPU（推荐：多GPU环境）
- PyTorch 2.1.2+
- NVIDIA Driver 支持 CUDA 11.8+

## 安装

### 使用 uv（推荐）

```bash
# 克隆仓库
git clone <your-repo-url>
cd dpo-training-project

# 创建并激活虚拟环境
uv venv --python=3.10
source .venv/bin/activate

# 安装依赖（包含 DeepSpeed）
uv sync
```

### 使用 pip

```bash
pip install -r requirements.txt
pip install deepspeed>=0.12.0
```

## 快速开始

### 1. 单GPU LoRA 训练

```bash
accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-lora" \
    --dataset_name "Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-5 \
    --beta 0.1 \
    --max_samples 10000
```

### 2. 多GPU DeepSpeed ZeRO-3 LoRA 训练

```bash
accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-zero3" \
    --dataset_name "Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-5 \
    --beta 0.1 \
    --max_samples 50000
```

### 3. 多GPU DeepSpeed ZeRO-3 全量微调

```bash
accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-full-zero3" \
    --dataset_name "argilla/ultrafeedback-binarized-preferences-cleaned" \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --learning_rate 5e-5 \
    --beta 0.1
```

### 4. 推荐配置：4×48GB GPU + 本地SFT模型 + HH-RLHF数据集

```bash
uv run accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "../sft-training-project/outputs/sft-mistral7b-zero3/checkpoint-400" \
    --output_dir "./outputs/dpo-mistral7b-full-zero3" \
    --dataset_name "../datasets/Anthropic/hh-rlhf" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-6 \
    --beta 0.1 \
    --num_train_epochs 2 \
    --max_prompt_length 2048 \
    --max_length 2048 
```

```
uv run accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "../sft-training-project/outputs/sft-mistral7b-zero3/checkpoint-400" \
    --output_dir "./outputs/dpo-mistral7b-lora" \
    --dataset_name "../datasets/Anthropic/hh-rlhf" \
    --use_lora \
    --lora_r 1024 \
    --lora_alpha 1024 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-6 \
    --beta 0.1 \
    --num_train_epochs 1
```

**配置说明**：
- **总批次大小**: 6 × 4 × 2 = 48（充分利用48GB显存）
- **训练轮数**: 3轮（HH-RLHF数据集的最佳轮数）
- **学习率**: 3e-5（全量微调适中学习率）
- **序列长度**: 2048（充分利用大显存）

## 配置文件说明

### Accelerate 配置 (`configs/accelerate_config.yaml`)

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_config_file: ./configs/deepspeed_zero3.json
  zero3_init_flag: true
  zero3_save_16bit_model: true
mixed_precision: bf16
num_processes: 2  # 根据GPU数量调整
```

### DeepSpeed ZeRO-3 配置 (`configs/deepspeed_zero3.json`)

关键特性：
- **ZeRO Stage 3**：参数分片，支持超大模型
- **CPU 卸载**：优化器和参数卸载到CPU节省显存
- **混合精度**：bf16 训练加速
- **梯度检查点**：进一步节省显存

## 参数详解

### 必需参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--model_id` | HuggingFace 模型 ID 或本地路径 | `mistralai/Mistral-7B-Instruct-v0.2` |
| `--output_dir` | 训练模型保存目录 | `./outputs/dpo-model` |

### 数据集参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset_name` | `Anthropic/hh-rlhf` | HuggingFace Hub 数据集名称 |
| `--max_samples` | `None` | 最大训练样本数 |

### LoRA 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_lora` | `False` | 启用 LoRA 微调 |
| `--lora_r` | `256` | LoRA 秩参数 |
| `--lora_alpha` | `128` | LoRA alpha 参数 |
| `--lora_dropout` | `0.05` | LoRA dropout 率 |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_train_epochs` | `1` | 训练轮数 |
| `--per_device_train_batch_size` | `2` | 每设备训练批次大小 |
| `--per_device_eval_batch_size` | `4` | 每设备评估批次大小 |
| `--gradient_accumulation_steps` | `1` | 梯度累积步数 |
| `--learning_rate` | `5e-5` | 学习率（比 SFT 小 10-100 倍） |
| `--max_prompt_length` | `1024` | 最大提示长度 |
| `--max_length` | `1512` | 最大序列长度 |
| `--beta` | `0.1` | DPO beta 参数（控制对齐强度） |

### 硬件优化

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_4bit` | `False` | 启用 4-bit 量化（与DeepSpeed不兼容） |
| `--use_flash_attention` | `False` | 启用 Flash Attention 2 |

## 支持的数据集

### Anthropic HH-RLHF
```bash
--dataset_name "Anthropic/hh-rlhf"
```
人类-AI 对话，包含有用/无害标注。

### UltraFeedback
```bash
--dataset_name "argilla/ultrafeedback-binarized-preferences-cleaned"
```
清理后的 UltraFeedback 数据集，包含二元偏好。

### 自定义数据集
您的数据集应具有以下结构：
```json
{
  "chosen": [
    {"role": "user", "content": "问题"},
    {"role": "assistant", "content": "好的回答"}
  ],
  "rejected": [
    {"role": "user", "content": "问题"},
    {"role": "assistant", "content": "差的回答"}
  ]
}
```

## 显存需求 (DeepSpeed ZeRO-3)

| 配置 | GPU 配置 | 批次大小 | 备注 |
|------|----------|----------|------|
| 7B + LoRA + ZeRO-3 | 2×16GB | 8 per GPU | 推荐 RTX 4090 |
| 7B + LoRA + ZeRO-3 | 4×12GB | 6 per GPU | RTX 4080 可用 |
| 7B + 全量 + ZeRO-3 | 2×24GB | 4 per GPU | RTX A6000 |
| 13B + LoRA + ZeRO-3 | 4×16GB | 4 per GPU | RTX 4090 |
| 70B + LoRA + ZeRO-3 | 8×24GB | 2 per GPU | A100/H100 |

## 训练监控

### TensorBoard
```bash
tensorboard --logdir ./outputs/dpo-model/runs
```

### 关键指标
- **Loss**：应随时间下降
- **Rewards/Chosen**：应增加（选择的回答获得更高奖励）
- **Rewards/Rejected**：应下降或保持稳定
- **Rewards/Margins**：应增加（选择和拒绝回答之间的差距）

## 高级用法

### 自定义 GPU 数量

修改 `configs/accelerate_config.yaml` 中的 `num_processes`：

```yaml
num_processes: 4  # 使用 4 GPU
```

### 自定义 DeepSpeed 配置

编辑 `configs/deepspeed_zero3.json` 调整：
- `stage3_max_live_parameters`：控制显存使用
- `offload_optimizer/offload_param`：是否卸载到CPU
- CPU 卸载会减慢训练速度但大幅节省显存

### 混合精度训练

在 `accelerate_config.yaml` 中设置：
```yaml
mixed_precision: bf16  # 或 fp16
```

### 断点恢复训练

使用 `--resume_from_checkpoint` 参数从保存的检查点继续训练：

```bash
# 从指定检查点恢复 DPO 训练
uv run accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "mistralai/Mistral-7B-Instruct-v0.2" \
    --output_dir "./outputs/dpo-mistral7b-continued" \
    --dataset_name "Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 4 \
    --learning_rate 5e-6 \
    --resume_from_checkpoint "./outputs/dpo-mistral7b-lora/checkpoint-500"

# 或使用不同的参数恢复训练
uv run accelerate launch --config_file configs/accelerate_config.yaml train_dpo.py \
    --model_id "../sft-training-project/outputs/sft-mistral7b-zero3/checkpoint-400" \
    --output_dir "./outputs/dpo-mistral7b-resumed" \
    --dataset_name "../datasets/Anthropic/hh-rlhf" \
    --use_lora \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-6 \
    --resume_from_checkpoint "./outputs/dpo-mistral7b-lora/checkpoint-800"
```

**注意**：
- `--model_id` 是基础模型，`--resume_from_checkpoint` 是要恢复的检查点
- 检查点路径应指向具体的 checkpoint 目录（如 `checkpoint-500`）
- 恢复训练时可以修改超参数（学习率、批次大小等）

## 最佳实践

### 学习率
- 使用比 SFT 小 10-100 倍的学习率
- 多GPU训练可以使用稍高的学习率
- 典型范围：`1e-6` 到 `1e-4`

### 批次大小
- **总批次大小** = `per_device_batch_size` × `num_gpus` × `gradient_accumulation_steps`
- 推荐总批次大小：32-128
- DeepSpeed 允许使用更大的批次大小

### Beta 参数
- 控制对齐强度
- 范围：`0.01` 到 `0.5`
- 更高的 beta = 与基础模型偏差更小

### 序列长度
- `max_prompt_length`：应覆盖 95% 的提示
- `max_length`：应覆盖 95% 的提示+回答
- 使用左截断保留重要的回答

## 故障排除

### 显存不足
1. 启用 CPU 卸载（已默认开启）
2. 减少 `per_device_train_batch_size`
3. 增加 `gradient_accumulation_steps`
4. 减少 `max_length`
5. 使用更多 GPU

### DeepSpeed 相关问题

```bash
# 检查 DeepSpeed 安装
python -c "import deepspeed; print(deepspeed.__version__)"

# 重新安装 DeepSpeed
pip install --upgrade deepspeed
```

### CUDA 内存错误
```bash
# 清理 CUDA 缓存
python -c "import torch; torch.cuda.empty_cache()"
```

### 多进程通信问题
```bash
# 设置环境变量
export NCCL_DEBUG=INFO
export CUDA_LAUNCH_BLOCKING=1
```

## 项目结构

```
dpo-training-project/
├── configs/
│   ├── accelerate_config.yaml    # Accelerate 配置
│   └── deepspeed_zero3.json      # DeepSpeed ZeRO-3 配置
├── outputs/                      # 训练输出目录
├── train_dpo.py                 # 主训练脚本
├── pyproject.toml               # 项目依赖
└── README.md                    # 说明文档
```

## 输出结构

```
outputs/dpo-model/
├── adapter_config.json          # LoRA 配置（如果使用 LoRA）
├── adapter_model.safetensors    # LoRA 权重（如果使用 LoRA）
├── pytorch_model.bin            # 完整模型权重（如果全量微调）
├── tokenizer.json               # 分词器文件
├── tokenizer_config.json
├── special_tokens_map.json
├── training_config.json         # 训练配置
├── runs/                        # TensorBoard 日志
└── checkpoint-*/                # 训练检查点
```

## 性能优化建议

### 网络优化
- 使用 InfiniBand 网络（如果可用）
- 确保节点间网络带宽充足

### 存储优化
- 使用 SSD 存储数据集
- 预下载并缓存模型和数据集

### 系统优化
```bash
# 设置 CPU 亲和性
export OMP_NUM_THREADS=8
export NCCL_TREE_THRESHOLD=0
```

## 引用

基于以下工作：
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [Phil Schmid's DPO Tutorial](https://huggingface.co/blog/dpo-trl)
- [DeepSpeed ZeRO](https://arxiv.org/abs/1910.02054)

## 许可证

本项目采用 MIT 许可证。