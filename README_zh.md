# 纳米鲸 🐳

一个使用 **DeepSeek-V4 架构** 从头训练的约 110M 参数语言模型。本仓库包含用于预训练和微调该模型的所有代码、配置和分词器。

## 模型

| 模型                      | 描述                              | 链接                                                            |
| ----------------------- | ------------------------------- | ------------------------------------------------------------- |
| **nanowhale-100m-base** | 预训练基础模型（在 FineWeb-Edu 上训练 5K 步） | [🤗 Hub](https://huggingface.co/cmpatino/nanowhale-100m-base) |
| **nanowhale-100m**      | SFT 聊天模型（在 SmolTalk 上训练 3K 步）   | [🤗 Hub](https://huggingface.co/cmpatino/nanowhale-100m)      |

## 架构

该模型以微型规模实现了完整的 DeepSeek-V4 特性集：

- **多头潜在注意力 (MLA)** — 8 个注意力头，1 个 KV 头 (MQA)，head_dim=96（32 RoPE + 64 NoPE），q_lora_rank=160
- **混合专家模型 (MoE)** — 4 个路由专家 + 1 个共享专家，top-2 路由，SwiGLU FFN（维度 640）
- **超连接 (Hyper-Connections)** — hc_mult=4，Sinkhorn 路由（2 次迭代）
- **多 Token 预测 (MTP)** — 1 个下一 Token 预测层

| 参数    | 值                         |
| ----- | ------------------------- |
| 总参数量  | ~110M（41M 嵌入层 + 69M 非嵌入层） |
| 隐藏层维度 | 320                       |
| 层数    | 8                         |
| 词表大小  | 129,280（DeepSeek-V4 分词器）  |
| 上下文长度 | 2,048 个 token             |

## 仓库结构

```
├── modeling_deepseek_v4.py         # DeepSeek-V4 模型实现
├── configuration_deepseek_v4.py    # 模型配置类
├── requirements.txt
├── configs/
│   ├── main_100m.yaml              # 训练超参数（100M 模型）
│   ├── debug.yaml                  # 快速调试配置（50 步）
│   └── fallback_under_1b.yaml      # 备用配置
├── scripts/
│   ├── train_pretrain.py            # 预训练（在 FineWeb-Edu 上使用 SFTTrainer）
│   ├── train_sft.py                 # SFT 微调（在 SmolTalk 上使用 SFTTrainer）
│   ├── eval_smoke.py                # 困惑度评估与生成
│   ├── chat.py                      # 交互式聊天
│   ├── upload_to_hub.py             # Hub 上传工具
│   ├── count_params.py              # 参数量统计
│   ├── prepare_data.py              # 数据准备
│   └── inspect_deepseek_v4.py       # 架构检查
└── tokenizer/
    ├── tokenizer.json
    └── tokenizer_config.json
```

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 预训练

```bash
python scripts/train_pretrain.py --config configs/main_100m.yaml
```

### SFT 微调

```bash
python scripts/train_sft.py
```

### 聊天

```bash
python scripts/chat.py
```

### 评估

```bash
python scripts/eval_smoke.py
```

## 训练结果

### 预训练（在 FineWeb-Edu 上训练 5,000 步）

| 指标 | 值 |
|---|---|
| 处理的 Token 数 | ~2.6B |
| 最终损失 | ~5.3 |
| Token 准确率 | 33.8% |
| 硬件 | 1× H100 80GB, bf16 |
| 吞吐量 | 72ms/步（使用 `torch.compile`） |

### SFT（在 SmolTalk 上训练 3,000 步）

| 指标        | 初始    | 最终    |
| --------- | ----- | ----- |
| 训练损失      | 15.41 | 10.22 |
| 评估损失      | 2.873 | 2.607 |
| Token 准确率 | 36.2% | 48.5% |

### 困惑度（保留的英文文本）

| 模型 | 困惑度 |
|---|---|
| 预训练模型 | 13.62 |
| SFT 模型 | 12.90 |

## 已知问题

- **bf16 NaN**：在此较小规模下，模型在 bf16 精度下会产生 NaN。推理和训练请使用 fp32 精度。这是由于超连接 (Hyper-Connections) 架构产生的值超出了 bf16 的范围。
- **`from_pretrained` 的局限性**：自定义架构会导致 `from_pretrained` 重新初始化部分权重。请改用手动 `load_state_dict` 加载（示例请参见模型卡片）。
- **大词表 / 小模型**：129K 的词表嵌入层占用了总参数的 37%，限制了语言建模的能力。

## 许可证

MIT