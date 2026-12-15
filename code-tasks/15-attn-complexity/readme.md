# code-tasks/15-attn-complexity —— 注意力 O(n²d) 复杂度实测 + ViT patch 序列长对照（≤10 min）

**计划出处**：LION 学习计划 v6 · W6（2026-12-14 – 12-20）动手日任务，前置 P8（W2 已学）+ papers/04-attention 已读；收官周唯一弹性项（v6 §六第 8 条）。
**论文事实来源**：Attention《Attention Is All You Need》arXiv:1706.03762，仓库副本 `papers/04-attention/attention2017.pdf` + `_extracted.txt` + `事实核验表.md`；ViT patch token 口径来自 `papers/18-vpt/_extracted.txt`（P15 "ViT: 196"）与 `papers/05-vit/patch_ablation.md`。
**环境**：CPU torch 2.14.1+cpu，seed=0，总耗时 0.9s（计划限时 ≤10 min = 600s，秒级实测）。

## 论文口径（全部反读自原文，代码内逐条标注）

| 数字 / 口径 | 出处 |
|---|---|
| Self-Attention 每层复杂度 O(n²·d)，Sequential O(1)，Max Path O(1) | Attention 原文 P6 Table 1（抽取文本命中 "O(n2 · d)"） |
| Recurrent O(n·d²)；Convolutional O(k·n·d²)；Restricted O(r·n·d) | 同上 Table 1 |
| Attention(Q,K,V)=softmax(QKᵀ/√d_k)V | 原文 Eq.1 |
| ViT-B/16 patch token=196（+1 CLS=197） | VPT 原文 P15 "ViT: 196" |
| CIFAR 32×32：patch=8→16 token，patch=4→64 token | `papers/05-vit/patch_ablation.md` 实测 |

## 文件

- `attn_complexity.py` —— 自包含实现：缩放点积注意力核心算子计时（扫 n、扫 d）+ FLOPs 解析计数 + ViT 序列长平方增长对照 + restricted 降本对照 + 可视化；运行写 `metrics.json` + `train.log` + `attn_scaling.png`
- `verify_attn_complexity.py` —— 反读校验（重跑主脚本 + metrics 断言 + 论文口径原文反读）
- `results.md` —— 结果与结论
- `attn_scaling.png` —— 三面板：time~n（log-log）/ time~d（log-log）/ ViT 序列长 FLOPs 对照

## 运行

```bash
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe attn_complexity.py
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_attn_complexity.py
```

## 结果速览

FLOPs 解析标度精确 n^2.000 / d^1.000，严格证明 O(n²d)；墙钟 time~n^1.396 / d^0.801（CPU BLAS 多线程与缓存噪声下仍 confirms 超线性/正相关）；ViT 序列 17→197（11.6×）使 attention FLOPs 增长 134.3× = (197/17)²，restricted（r=16）降到 8.12%。

## 达标判据（严格证据 vs 参考证据，不混用）

- **严格证据**：FLOPs 解析指数 n=2.000 / d=1.000（理论复杂度计数，精确成立）；ViT 197/17 FLOPs 比=(197/17)²；原文口径反读全通过。
- **参考证据**：CPU 墙钟 time~n^1.396（>1 超线性）、time~d^0.801（>0.3 正相关）。**墙钟指数不作为 O(n²d) 的硬判据**——CPU 上 BLAS 多线程、L2 缓存、内核启动开销使小 n 点被系统性抬高，log-log 拟合指数稳定偏低（1.3–1.5 区间），属正常现象，不改写理论复杂度。
- **算力**：0.9s ≤ 600s ✓。

## 明确不做的

- 不做端到端 Transformer 训练（本任务只测注意力核心算子的标度律）。
- 不测 GPU / 分布式（本机 CPU torch 2.14.1+cpu；论文 Table 2 FLOPs 是端到端翻译模型，非本任务口径）。
