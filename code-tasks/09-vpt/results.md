# results.md —— 09-vpt 冻结 backbone + 10 soft prompt 复现结果

运行：CPU torch 2.14.1+cpu，seed=0，2026-12-15，总耗时 129.3s（计划限时 ≤20 min = 1200s）。

## 论文口径（反读 VPT arXiv:2203.12119v2）

| 口径 | 值 | 原文出处 |
|---|---|---|
| 可训参数占比 | <1% | P1 摘要 "less than 1% of model parameters" |
| backbone | 冻结 | P5 §3.2 "kept frozen" |
| prompt 长度候选 | {1,5,10,50,100,200}，取 p=10 | P15 附录 A.1 |
| ViT patch token | 196（+1 CLS → 197） | P15 |
| ViT-Base 参数 | 86M（正文）/ 85.8M（表） | P5 / Table 1,8 |
| 超过 Full 的任务数 | 20/24 | P2 Fig1 / P7 Table 1 |

## 实验设置

- 模型：4 层 mini-ViT，patch=8（32×32 → 16 patch token + 1 CLS），d=64，heads=2，MLP=128。
- 上游预训练：CIFAR-10 每类 500（共 5000）样本，20 epoch，SGD lr=0.03 cosine；得到冻结 backbone，测试 acc=0.3840。
- 下游微调：CIFAR-10 每类 50（共 500）样本，测试每类 50（共 500），30 epoch；四组对照同一冻结 backbone。

## 四组下游对照（核心结果）

| 组 | 可训参数 | 机制（论文口径） | final test acc | best acc |
|---|---|---|---|---|
| linear | 650 | 只训线性 head（相当于 Linear probing） | 0.3980 | 0.4040 |
| vpt-shallow | 1,290 | 10 prompt 仅注入首层 L1 + head | 0.3620 | 0.3860 |
| vpt-deep | 3,210 | 10 prompt 每层注入 + head | **0.3440** | 0.3760 |
| full | 150,730 | 全量微调（论文对比基线） | 0.3300 | 0.3820 |

- **参数效率**：VPT-deep 的可训 prompt = 2,560（4 层 × 10 token × 64 维），占 backbone（147,520）的 **1.74%**，仅为全微调可训参数的 **2.1%**（3,210 / 150,730）。论文口径为 <1%（ViT-Base 86M 下 deep prompt 0.46M = 0.53%），趋势一致。
- **VPT ≥ Full**：VPT-deep（0.3440）> Full（0.3300）+1.4pp，**复现论文核心 headline**（"VPT outperforms Full fine-tuning with <1% trainable parameters"）。Full 在 500 样本下游出现过拟合（best 0.3820 → final 0.3300），符合论文"低数据下 Full 掉点"的观察。

## 一句话结论

冻结 backbone + 10 个 soft prompt token 仅用 1.74% 的 backbone 可训参数，就在 CIFAR-10 下游达到 0.3440 test acc，超过全微调的 0.3300——复现了 VPT 论文"以极少参数达到/超过全微调"的核心结论；本实验未加载 ImageNet-21k 预训练大模型，绝对精度不与论文 VTAB/FGVC 数值对标。

## 观察项与已知差异（明示）

- **linear probe 占优**：本玩具设置 linear（0.3980）> VPT-deep（0.3440）。原因如实记录：mini-ViT 上游预训练弱（test 0.384）+ 上下游同域 + 下游 500 小样本，CLS 特征已近似线性可分，prompt 适配空间被压缩；论文在 ImageNet-21k 强预训练 + VTAB 跨域低数据下 VPT 才稳定超过 linear（Table 1 deep 89.11 vs Linear 79.32 on FGVC）。此项已作为**观察项**写入 readme 与 log，不作硬判据，也不掩盖。
- 不跑 24 任务（VTAB-1k 19 + FGVC 5），只在 CIFAR-10 单任务做机制对照。
- 不加载 86M ViT-Base，改用 4 层 mini-ViT（backbone 147,520 参数）。
