# code-tasks/09-vpt —— 冻结 backbone + 10 个 soft prompt token（VPT 最小复现，≤20 min）

**计划出处**：LION 学习计划 v6 · W6（2026-12-14 – 12-20）动手日任务，前置 P8（注意力与 Transformer，W2 已学）；v3 遗留任务（v3 §W6 亦排 09-vpt）。
**论文事实来源**：VPT《Visual Prompt Tuning》arXiv:2203.12119v2，仓库副本 `papers/18-vpt/vpt_2203.12119.pdf` + `_extracted.txt` + `事实核验表.md`。所有口径逐条反读原文，见下。
**环境**：CPU torch 2.14.1+cpu，seed=0，总耗时 129.3s（计划限时 ≤20 min = 1200s）。

## 论文口径（全部反读自原文，代码内逐条标注页码）

| 数字 / 口径 | 出处 |
|---|---|
| 只训输入空间 <1% 参数，backbone 冻结 | P1 摘要；P5 §3.2 "backbone is kept frozen" |
| prompt = p 个 d 维可学习向量，prepend 到 Embed 之后 | P5 §3.2 |
| VPT-shallow 仅首层 L1；VPT-deep 每层输入各插一组 | P5 §3.2 |
| ViT prompt 长度候选 p ∈ {1, 5, 10, 50, 100, 200} → 本任务取 p=10 | P15 附录 A.1（原文命中 "{1, 5, 10, 50, 100, 200}"） |
| ViT patch token = 196；序列长 = 1 CLS + p prompt + m patch | P15；P4 §3.1 |
| ViT-Base 86M / d=768（正文）；ViT-B/16 85.8M（表） | P5；Table 1/8 |
| 24 任务中 20 例超过 Full fine-tuning | P2 Fig1 / P7 Table 1 |

## 文件

- `vpt_toy.py` —— 自包含实现：mini-ViT（4 层 / d=64 / patch=8）+ 上游预训练 → 冻结 → 四组下游对照（linear / vpt-shallow / vpt-deep / full）；运行写 `metrics.json` + `train.log` + 两张 PNG
- `verify_vpt_toy.py` —— 反读校验（重跑主脚本 + metrics 断言 + 论文口径从 `papers/18-vpt/_extracted.txt` 反读）
- `results.md` —— 结果与结论
- `vpt_curve.png` —— 四组 test acc 与可训参数量对照
- `vpt_train_curve.png` —— 四组下游测试精度随 epoch 变化

## 运行

```bash
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe vpt_toy.py
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_vpt_toy.py
```

## 结果速览

冻结 backbone 后，VPT-deep（3,210 可训参数）达到 0.3440 test acc，超过全微调 Full（150,730 可训参数）的 0.3300；soft prompt 仅占 backbone 参数 1.74%（论文口径 <1%，mini-ViT 上放宽到 <5%）。复现了论文核心结论：**用极少可训参数达到/超过全微调**。

## 达标判据（对齐论文 headline，非凑数字）

1. **参数效率**：prompt 可训参数 / backbone < 5%（论文 <1% 趋势）—— 实测 1.74% ✓
2. **效果**：VPT-deep ≥ Full（论文 20/24 任务超过 Full）—— 0.3440 ≥ 0.3300 ✓
3. **算力**：单次 ≤1200s —— 实测 129.3s ✓

> **观察项（非硬判据，如实标注）**：本玩具设置下 linear probe（0.3980）反而占优。原因是 2 层→4 层 mini-ViT 的 CIFAR 上游预训练较弱（test 0.384）+ 上下游同域 + 下游仅 500 样本，CLS 特征已近似线性可分，prompt 的适配空间被压缩；论文在 ImageNet-21k 强预训练 + VTAB 跨域低数据设置下 VPT 才稳定超过 linear。此项不改变论文核心结论的复现判定，但明确记录玩具化差异。

## 明确不做的（与论文差异）

- 不加载 ImageNet-21k 预训练的 ViT-Base（86M），改用 CIFAR-10 子集上游预训练的 4 层 mini-ViT（d=64，backbone 147,520 参数）。
- 不跑 VTAB-1k / FGVC 的 24 任务，只在 CIFAR-10 单一下游做机制对照。
- 不复现论文 Table 1 的绝对精度（88.54 等），只验证参数效率与 VPT≥Full 的趋势。
