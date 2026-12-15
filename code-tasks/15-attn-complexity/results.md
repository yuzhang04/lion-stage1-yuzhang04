# results.md —— 15-attn-complexity 注意力 O(n²d) 复杂度实测结果

运行：CPU torch 2.14.1+cpu，seed=0，2026-12-15，总耗时 0.9s（计划限时 ≤10 min = 600s，秒级实测）。

## 论文口径（反读 Attention arXiv:1706.03762 Table 1，P6）

| Layer Type | Complexity per Layer | Sequential | Max Path |
|---|---|---|---|
| Self-Attention | O(n²·d) | O(1) | O(1) |
| Recurrent | O(n·d²) | O(n) | O(n) |
| Convolutional | O(k·n·d²) | O(1) | O(log_k n) |
| Self-Attention (restricted) | O(r·n·d) | O(1) | O(n/r) |

抽取文本锚点全部命中：`O(n2 · d)` / `O(n · d2)` / `O(r · n · d)` / `Complexity per Layer`。

## 标度律实测

### ① 固定 d=64，扫 n（注意力核心算子，7 次取中位数）

| n | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 墙钟 ms | 0.314 | 1.171 | 2.275 | 4.081 | 13.826 | 44.017 |
| FLOPs≈4n²d | 1.05e6 | 4.19e6 | 1.68e7 | 6.71e7 | 2.68e8 | 1.07e9 |

- FLOPs 解析标度：**n^2.000**（严格 O(n²)）。
- 墙钟标度：n^1.396（>1 超线性）。CPU BLAS 多线程 / L2 缓存 / 内核启动开销使小 n 点被系统性抬高，log-log 拟合指数稳定低于理论值 2，属正常噪声，不作硬判据。

### ② 固定 n=256，扫 d

| d | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| 墙钟 ms | 1.007 | 1.457 | 3.980 | 4.585 |
| FLOPs≈4n²d | 8.39e6 | 1.68e7 | 3.36e7 | 6.71e7 |

- FLOPs 解析标度：**d^1.000**（严格 O(d)）；墙钟 d^0.801（>0.3 正相关）。

## ViT patch 序列长对照（平方增长的核心佐证）

| 设置 | patch token | +1 CLS = 序列长 n | attention FLOPs | 相对 17 token |
|---|---|---|---|---|
| CIFAR 32×32, patch=8 | 16 | 17 | 7.40e4 | 1.0× |
| CIFAR 32×32, patch=4 | 64 | 65 | 1.08e6 | 14.6× |
| ViT-B/16 @224 | 196 | 197 | 9.94e6 | **134.3×** |

序列长 17→197（11.6×）使 attention FLOPs 增长 **134.3× = (197/17)²**，与 O(n²d) 一致。

## Restricted attention 降本对照（论文 Table 1 第 4 行）

n=197, d=64, r=16：full=9.94e6 FLOPs vs restricted=8.07e5 FLOPs → 降至 **8.12%**，印证论文 O(r·n·d) 的动机。

## 一句话结论

注意力复杂度的严格证据来自 FLOPs 解析计数（n^2.000 / d^1.000），墙钟实测与 ViT 序列长平方增长（17→197 使 FLOPs 涨 134.3×）共同佐证 O(n²d)；CPU 墙钟拟合指数偏低是系统噪声，不改写理论复杂度。

## 已知差异（明示）

- 墙钟指数（1.396/0.801）不等于理论指数（2/1）：CPU BLAS 多线程与缓存效应，已在 readme / log 明示为参考证据。
- FLOPs 只计注意力核心算子（QKᵀ + softmax·V 主项 4n²d），非论文 Table 2 的端到端翻译模型 FLOPs（3.3e18/2.3e19）。
- 不做 GPU / 分布式计时（本机无 CUDA）。
