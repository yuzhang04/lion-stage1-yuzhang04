# CS231n 第 8 讲：注意力机制与 Transformer｜完整直白版知识点总结

> 配套视频：`BV1YJ3PzLEiW` P8「8.Lecture 8 注意力机制与Transformer」
> 定位：全课程的**架构分水岭**。此前只有两种结构（网格用 CNN、序列用 RNN），这一讲引入第三种，后来它把前两种的地盘都吃掉了

---

## 0. 元信息与来源核对

| 项目 | 内容 |
|---|---|
| B 站分 P | `page=8`，`part=8.Lecture 8 注意力机制与Transformer`，`cid=33351797242` |
| 时长 | **3991 s = 1:06:31** |
| 对应官方录像 | Stanford CS231n **Spring 2025 Lecture 8: Attention and Transformers**，约 **1:06:31** → 完全一致 |
| 2025 课表条目 | 04/24，**Lecture 8: Attention and Transformers**，讲者 **Justin Johnson**；大纲：**Self-Attention / Transformers** |
| 2026 课表条目 | Apr 23，同名同大纲（Self-Attention / Transformers） |
| 讲义 | 2025 版 `slides/2025/lecture_8.pdf`；2026 版 `slides/2026/lecture_8.pdf`（**124 页**）；另有 section 5《RNNs & Transformers》复习讲义 |
| 建议阅读 | Attention Is All You Need、Lilian Weng《Attention? Attention!》、The Illustrated Transformer、ViT 论文 |
| 前接 / 后接 | L7 循环神经网络 → **L8** → L9 目标检测 / 分割 / 可视化 |

### 版本差异（本讲中等）

两版讲义**主干大致相同**，但：

- **2026 版新增 2 页**：**RoPE**、**QK-Norm**；
- 2026 版末尾还有「2017 年后的四个改动」：**Pre-Norm、QK-Norm、SwiGLU、MoE**；**2025 版这一节有 RMSNorm**，2026 版移到第 9 讲开头的 Transformer 回顾；
- **2025 录像字幕**可查到：RNN 翻译与 attention、self-attention 的矩阵运算、排列等变、位置编码、masked 与 multi-head、RNN／卷积／self-attention 比较、Transformer block、ViT 概述，结尾是 Transformer 总结；
- **字幕没有**：RoPE、QK-Norm、Flash Attention、Pre-Norm、SwiGLU、MoE，也没有 `224×224 / 16×16 patch` 这类具体数字例子。

**本笔记处理**：第 1–10 节是两版与录像共有的主干（你看视频会逐段看到），第 11 节把 2026 讲义新增内容单列并明确标注，看录像时不会遇到。

---

## 1. 一句话讲完

**别再让整句话挤进一个向量。** RNN 翻译时，encoder 读完整个句子只交出最后一个隐藏状态，长句子的信息全堵在这一个固定大小的向量里。注意力机制的解决办法是：**每要输出一个词，就回头把输入的所有位置都看一遍，按相关性加权取回信息**。

把这个操作从 RNN 里剥出来，就是一个「作用在**向量集合**上的通用运算」：每个 query 去和所有 key 算相似度、softmax 成权重、再对 value 加权求和 —— **全是矩阵乘法，能并行**。用它堆成 Transformer block，再把图片切成 patch 当 token，就得到 ViT。

一句话记忆点：**self-attention = 每个位置给所有位置打分，然后按分数把大家的信息混一份；整层只有 4 次矩阵乘法。**

---

## 2. 全讲地图

```
【动机】RNN seq2seq 把整句压成一个向量 c → Bahdanau attention 每步回看所有 encoder 状态
        ↓
【抽象】Attention = 集合上的检索运算
        K=XW_K  V=XW_V  E=QKᵀ/√D_Q  A=softmax(E,逐行)  Y=AV → §4.2
        cross-attn：Q 异源 ｜ self-attn：Q=XW_Q（fused QKV）→ §4.3
        ↓
【四个性质】
  ① 排列等变 F(σX)=σF(X) → 位置编码 / RoPE → §6.1
  ② mask 置 −∞ → 因果语言模型（ViT 不 mask）→ §6.2
  ③ H 个 head 并行 → 拼接后投影回 D → §6.3
  ④ 4 次矩阵乘；瓶颈 H×N×N（N=100K,H=64≈1.192 TB）→ Flash Attention → §6.4
        ↓
【Transformer block】MHA → 残差+LayerNorm → MLP(D→4D→D) → 残差+LayerNorm
        6 次矩阵乘；attention 是唯一跨向量交流通道 → §8
        ↓
【两大应用】
  语言：token embedding → masked block 堆叠 → 词表分数（自回归）→ §9
  视觉：224²×3 → 196 个 16²×3 patch（768 维）→ 投影到 D → 2D 位置编码
        → 不 mask → 平均池化/[CLS] → D→C 分类 → §10
        ★ 展平+投影 ≡ 16×16 / stride16 / 3→D 卷积 → §10.2
        ↓
暗线一：三种序列处理（RNN 串行 / CNN 网格 / attention 集合）——
        attention 用 O(N²) 计算换并行与一层全局；归纳偏置弱 → ViT 更吃数据 → §7
暗线二：2026 讲义新增 RoPE/QK-Norm/Pre-Norm/SwiGLU/MoE/FlashAttention
        录像里没有 → §11；版本三方对照 → §17.2
```

---

## 3. 动机：RNN 翻译模型卡在一个向量

### 3.1 问题（直白）

seq2seq 翻译例子：把「we see the sky」翻成意大利文「vediamo il cielo」。

```
Encoder RNN 一个词一个词读完 → 只把最后那个隐藏状态 c 交给 Decoder
```

`c` 得同时装下整句的语义、词序、细节。句子一长，**所有信息都得挤进这一个固定大小的向量** —— 这就是瓶颈。

### 3.2 Bahdanau et al. 2015 的解法（三步）

decoder 每生成一个词，都**回头看 encoder 的所有隐藏状态**：

1. 用上一步的 decoder 状态 `s_{t−1}` 与每个 encoder 状态 `hᵢ` 算**对齐分数** `e_{t,i}`（讲义里 `f_att` 是一个线性层）；
2. `softmax` 把分数变成权重 `a_{t,i}`；
3. 用权重加权求和 `hᵢ`，得到这一步**专属**的 context 向量 `c_t`。

**两个好处**：每个时间步用不同的 context，不再靠一个向量硬扛；这些权重还能画成对齐图，直接看出翻译某个词时模型在看原文哪几个词。

### 3.3 关键抽象（本讲真正的转折点）

讲义点出：这里藏着一个**不需要 RNN** 的通用运算 ——

```
decoder 状态  = query（我在找什么）
encoder 状态  = 数据向量（去哪里找）
每个 query 看遍所有数据向量 → 产出一个输出
```

把 RNN 拿掉，剩下的就是 attention layer。

---

## 4. 抽象：Attention 是「集合上的检索运算」

### 4.1 Q / K / V 的搜索引擎类比（最直白的理解）

| 角色 | 类比 | 作用 |
|---|---|---|
| **Query** | 你输入的搜索词 | 表达「我想找什么」 |
| **Key** | 每条结果的索引 / 标题 | 用来跟 query 算「匹不匹配」 |
| **Value** | 结果页里的实际内容 | 匹配后真正被取回、被加权汇总的信息 |

**为什么要把 K 和 V 分开**：让网络能用两套不同的表示 —— 一套专门负责「算相似度」，一套专门负责「贡献内容」。两者都是学出来的线性投影。

### 4.2 通用 attention layer 的完整计算（必须能默写形状）

```
输入：Query 集合   Q  [N_Q × D_Q]
      数据向量集合 X  [N_X × D_X]

K = X W_K        [N_X × D_Q]        W_K: [D_X × D_Q]
V = X W_V        [N_X × D_V]        W_V: [D_X × D_V]

E = Q Kᵀ / √D_Q  [N_Q × N_X]        E_ij = qᵢ · kⱼ / √D_Q
A = softmax(E, dim=1)  [N_Q × N_X]  每个 query 对「所有 key」归一化
Y = A V          [N_Q × D_V]        Yᵢ = Σⱼ A_ij · Vⱼ
```

**为什么要除以 `√D_Q`（高频问答）**：`D_Q` 大时，点积 `q·k` 的数值量级随维度增大，softmax 会被推到饱和区、**梯度趋近 0**；除以 `√D_Q` 把方差拉回约 1，训练才稳定。

### 4.3 cross-attention 与 self-attention

| | Query 从哪来 | 典型用途 |
|---|---|---|
| **Cross-attention** | 与 X **不同来源**（如 decoder 状态查 encoder 状态） | 原始 seq2seq attention、Flamingo 里文字查图像（第 16 讲） |
| **Self-attention** | **也从同一组 X 投影出来**：`Q = XW_Q` | Transformer 主体；每个输入产出自己的输出，且该输出混入了所有输入的信息 |

工程上三个投影常**合并成一次矩阵乘法**（fused QKV），在现代硬件上更快：

```
[Q K V] = X [W_Q W_K W_V]
```

---

## 5. Self-Attention 完整形状（本讲最该默写的一页）

```
输入 X          [N × D_in]
Q = X W_Q       [N × D_out]
K = X W_K       [N × D_out]
V = X W_V       [N × D_out]
E = Q Kᵀ / √D_Q [N × N]       ← 每个位置对「所有位置」的分数
A = softmax(E)  [N × N]       ← 逐行归一化（每一行是一个概率分布）
Y = A V         [N × D_out]   ← Yᵢ = Σⱼ A_ij Vⱼ
```

讲义注明：**几乎总是 `D_Q = D_V = D_out`**。输出数量与输入数量相同（都是 N），但**每个输出都看过全部 N 个输入** —— 这就是「一层即全局感受野」的来源。

> 校验铁律：`Y.shape == X.shape`（当 `D_in = D_out` 时），`A` 必须是 `N×N` 且每行和为 1。形状错配是作业里最常见的 bug。

---

## 6. 四个性质，决定了 Transformer 长成什么样

### 6.1 它不知道顺序 → **排列等变**

把输入顺序打乱，Q、K、V、相似度、权重、输出全都跟着以同样方式打乱，其他什么都没变：

```
F(σ(X)) = σ(F(X))        permutation equivariant
```

- **优点**：self-attention 天生适合处理**集合**（点云、一组 patch、无序 token）；
- **问题**：处理句子时分不出「狗咬人」和「人咬狗」。

**两种解法**：
- **位置编码（positional encoding）**：给每个输入加上一个「位置索引的固定函数」（也可以是可学习的 lookup table）。录像讲了这一种；
- **RoPE（旋转位置编码）**：把位置映射成角度、旋转 query 与 key，使点积**只依赖两者的相对位置** —— **2026 版讲义新增，2025 录像没有**。

### 6.2 可以用遮罩限制它看哪 → **Masked self-attention**

把「不该看」的相似度改成 `−∞`，softmax 后这些位置的权重恰好为 0。语言模型用它实现**因果掩码**：每个 token 只能看到自己和前面的 token，不能偷看答案。

> 注意对比：**ViT 不加 mask**（图像 patch 之间互相全可见），**LLM 必须加 mask**。

### 6.3 可以平行跑好几份 → **Multi-head attention**

并行跑 H 份独立的 self-attention（每份叫一个 head，有自己的投影矩阵），把 H 个输出**拼接**后再线性投影回原维度 `D`。每个 head 可以关注不同子空间 / 不同关系（语法、位置、语义等）。实现上全靠批量矩阵乘，几乎不增加串行开销。

设每头维度 `D_H`，则 `H × D_H ≈ D`。

### 6.4 整层只是四次矩阵乘法（也是复杂度瓶颈）

| 步 | 操作 | 形状 |
|---|---|---|
| 1 | QKV 投影 | `[N×D] × [D×3HD_H]` |
| 2 | QK 相似度 | → `[H × N × N]` |
| 3 | 用 A 加权 V | → `[H × N × D_H]` |
| 4 | 输出投影 | `[N×HD_H] × [HD_H×D]` |

**瓶颈全在第 2 步的 `H×N×N` 注意力矩阵**。讲义举例：`N = 100K`、`H = 64` 时，光这个矩阵就约需 **1.192 TB** 显存，GPU 根本装不下。

**解法（2026 讲义，录像未讲）**：**Flash Attention** 把第 2、3 步**融合**计算，不把完整的 N×N 注意力矩阵物化出来，于是极长的 N 也变得可行。

---

## 7. 三种处理序列的方式（讲义「最值得记的一页」）

| | **RNN** | **卷积** | **Self-attention** |
|---|---|---|---|
| 适用数据 | 一维**有序**序列 | N 维**网格** | **向量集合** |
| 长距离依赖 | 理论上好，`O(N)` | **差**，要叠很多层或大核才看得远 | **好**，每个输出直接看所有输入 |
| 并行化 | **不行**，隐藏状态必须按时间步顺序算 | 可以 | **可以**，就是 4 次矩阵乘 |
| 代价 | 串行、慢 | 归纳偏置强 | **贵：`O(N²)` 计算、`O(N)` 内存** |

关于最后那格的两点说明：

1. **`O(N²)` 计算**是硬代价：每个位置都要和所有位置算一次相似度，`N` 翻倍 → 计算量变 4 倍；
2. 讲义表格写 **`O(N)` 内存**，指的是**不物化完整注意力矩阵**（逐行计算或 Flash Attention）的情形；标准实现若把 `N×N` 的 `A` 存下来，内存仍是 `O(N²)`。答题时把这点说清楚不会失分。

**Section 5 复习讲义补的一个角度（很适合当论述题答案）**：

- **RNN 归纳偏置强**：天生带时间结构、假设「邻近相关」，所以数据少也能训；
- **Transformer 归纳偏置弱**：不假设顺序、不假设局部性，什么都得从数据里学 —— 这解释了 **ViT 比 CNN 更吃数据**：CNN 只需学「关注什么」，ViT 还得先学「怎么关注」。

---

## 8. Transformer Block：把零件装起来

Vaswani et al., 2017, *Attention Is All You Need*。一个 block 由下往上：

```
① Multi-Head Self-Attention     ← 所有向量在这里「互相交流」
② 残差连接 + LayerNorm
③ MLP / FFN（两层，经典 D → 4D → D） ← 对每个向量「独立」加工
④ 再一次残差连接 + LayerNorm
```

整个 Transformer 就是**一叠相同的 block**。讲义强调三件事：

1. **self-attention 是向量之间唯一的交流通道**；
2. **LayerNorm 与 MLP 都逐向量独立处理**，不跨位置交换信息；
3. 大部分计算只是 **6 次矩阵乘法**（self-attention 4 次 + MLP 2 次），所以极易扩展与并行。

> **LayerNorm vs BatchNorm（第 6 讲）**：BN 逐通道、跨 batch 算统计量；LN 对**每个向量自己**算统计量，不依赖 batch，天然适合变长序列与 Transformer。

讲义还有一句值得记的总结：**从 2017 年到现在，架构本身几乎没变，只是规模大了很多**（层数从几十到上百，参数从百万到万亿）。

---

## 9. 用在语言：LLM 长什么样

```
输入 token → 查 embedding 矩阵 [V × D] → 词变成 D 维向量
          → 一叠 Transformer block（每个 block 用 MASKED attention）
          → 输出投影 [D × V] → 每个位置得到词表上的分数 → 预测下一个词
```

`V` 是词表大小。因为加了因果掩码，这就是自回归语言模型的标准骨架。

---

## 10. 用在影像：ViT —— 把图片变成一串「词」

Dosovitskiy et al., ICLR 2021, *An Image is Worth 16x16 Words*。

**核心问题**：图像不是一串词，怎么喂给 Transformer？答案是**切成 patch 当 token**。

### 10.1 六步流程（含具体数字）

以 `224×224×3` 为例：

```
① 输入图像 224×224×3
② 切成 16×16 的不重叠 patch → (224/16)² = 196 个 patch
③ 每个 patch 展平：16×16×3 = 768 维 → 线性投影成 D 维向量
④ 加位置编码（告诉模型 patch 的二维位置；否则排列等变会让它对布局失明）
⑤ 不做 mask：每个 patch 都能看到其他所有 patch
⑥ Transformer 输出 N 个 D 维向量 → 平均池化成 1 个 → 线性层 D→C 出类别分数
```

### 10.2 本讲最漂亮的一句洞察（必考）

第 ③ 步「展平 + 线性投影」**等价于一个 `16×16`、`stride=16`、3 输入通道、D 输出通道的卷积**。

**ViT 的第一层就是一个大步长卷积**，后面全交给 self-attention。这一句把第 5 讲的 CNN 和 Transformer 直接焊在了一起 —— 也说明两者不是对立关系，而是「局部归纳偏置放在第几层」的差别。

### 10.3 与 CNN 的取舍（直白）

| | CNN | ViT |
|---|---|---|
| 感受野 | 要叠很多层才长到全局 | **一层就全局** |
| 归纳偏置 | 强（局部性、平移等变写死在架构里） | 弱，全靠数据学 |
| 数据需求 | 较少 | **更多**（要学「怎么聚焦」） |
| 代价 | 随图像尺寸线性增长 | `O(N²)`，N = patch 数 |

> **口径提示**：课程讲义第 ⑥ 步用**平均池化**；ViT 原论文用的是一个可学习的 **`[CLS]` token**。两种做法都存在，别混。第 12 讲的 MAE / DINO 沿用 `[CLS]` 体系（DINO 的可视化就是 `[CLS]` 对各 patch 的 attention）。

---

## 11. 【2026 讲义新增，录像里没有】2017 年后的常见改动

> 看 B 站 P8 时**不会**遇到这一节；录像结尾是 Transformer 总结。以下内容按 2026 版讲义（124 页）补全，属知识拓展。

| 改动 | 做什么 | 为什么 |
|---|---|---|
| **Pre-Norm** | 把 LayerNorm 从残差「外面」移到**残差分支里面** | 原版 Post-Norm「有点怪」：模型较难学出恒等函数，深层训练不稳 |
| **QK-Norm** | 算相似度之前先归一化 query 与 key | 防止点积爆炸 / 梯度突波，稳定大模型训练 |
| **SwiGLU** | MLP 换成 `Y = (σ(XW₁) ⊙ XW₂) W₃` | 中间维取 `H = 8D/3` 时**参数量与原 MLP 相同**，效果更好（Shazeer 2020） |
| **MoE** | 每个 block 学 `E` 组 MLP，每个 token 只路由到其中 `A` 组 | **参数量变 E 倍，计算量只 ∝ A** —— 用稀疏激活换规模（Shazeer 2017） |
| **RoPE** | 位置编码改成旋转 q/k，点积只依赖相对位置 | 更好的长度外推（2026 新增页） |
| **Flash Attention** | 不物化 `N×N` 注意力矩阵 | 见第 6.4 节 |

**版本注记**：2025 版讲义这一节有 **RMSNorm** 一页，2026 版把它移到了第 9 讲开头的 Transformer 回顾里。

---

## 12. 常见坑与易混点（15 条）

1. **除以 `√D_Q` 的理由**是防止点积量级过大导致 softmax 饱和、梯度消失，不是「为了归一化到 0–1」。
2. **softmax 沿哪个维度**：`softmax(E, dim=1)`，即**每一行（每个 query 对所有 key）**归一化，不是对整个矩阵或按列。
3. **排列等变 ≠ 排列不变**：打乱输入输出跟着同样打乱（等变），不是输出不动（不变）。第 5 讲 CNN 是平移**等变**、池化近似**不变**，同一组概念。
4. **masked / 不 mask**：LLM 必须 mask，ViT 不 mask。
5. **LayerNorm 不是 BatchNorm**：不跨 batch，逐向量算。
6. **ViT 的 `[CLS]` 与平均池化**：讲义用后者，原论文用前者，别写成唯一方案。
7. **`O(N²)` 的 N 是什么**：是 **token / patch 数量**，不是图像边长、也不是通道数。ViT 里 `224²` 图切 16² patch → N=196；若切 8² patch → N=784，注意力计算量涨 **16 倍**。
8. **Q/K/V 都是学出来的线性投影**，不是输入本身；只有位置编码通常是固定函数或独立的可学 lookup。
9. **把 1.192 TB 当成精确值**：那是讲义在 `N=100K、H=64` 下的**量级估算**（按 2 字节/元素算得 1.28 TB，同量级）；作用是指出 `H×N×N` 是瓶颈，不是让你背精确数字。
10. **注意力矩阵形状写错**：`QKᵀ` 是 `[H×N×N]` 而非 `[N×D×D]`；`A` 的**每一行**和为 1；`Y=AV` 后须拼接 H 个头再投影回 `[N×D]`。默写时先写形状再写公式。
11. **以为 Flash Attention 改了数学**：它只改**计算顺序 / 是否物化 N×N 矩阵**，输出与标准 attention 数学等价；别答成「近似注意力」。
12. **把「参数量 E 倍、计算量 ∝ A」当成矛盾**：MoE 的 E 组 MLP 只有被路由到的 A 组参与前向反向，其余 E−A 组只占显存不占计算 —— 这正是稀疏激活的意义。
13. **SwiGLU 的中间维记成 `4D`**：原版 MLP `D→4D→D` 参数 `2·D·4D=8D²`；SwiGLU 三个矩阵 `3·D·(8D/3)=8D²` —— **参数量相同**才是它取代原 MLP 的原因。
14. **把「ViT 第一层=卷积」当成「ViT 就是 CNN」**：等价的只是 patch 嵌入那一步（16×16 / stride16 / 3→D），后续 self-attention 没有局部性归纳偏置；差别在「局部偏置放在第几层」，不是架构对立。
15. **把 2026 讲义新增内容当录像内容**：RoPE、QK-Norm、Pre-Norm、SwiGLU、MoE、Flash Attention 在 B 站 P8 录像里**都没有**（见 §11 与 §17.2）；答「讲义新增」可以，答「录像讲了」就错。

---

## 13. 与前后讲的衔接（这一讲为什么是分水岭）

| 讲次 | 关系 |
|---|---|
| L4 反向传播 | attention 全是矩阵乘 + softmax，计算图里没有新算子，链式法则照旧；`A = softmax(E)` 的反向是第 2 讲的老朋友 |
| L5 CNN / 卷积 | **ViT 第一层 = 16×16 stride 16 卷积**；第 5 讲的「感受野」概念在这里一层就到全局 |
| L6 ResNet / BN | 残差连接直接复用；Pre-Norm 的动机正是「让恒等映射好学」；BN→LN 的差异见第 8 节 |
| **L7 RNN** | seq2seq 的单向量瓶颈**就是 attention 的动机**；A2 用 RNN 做 image captioning，A3 Q1 改成 Transformer 做同一任务 |
| L9 检测 | **DETR** 用 Transformer 做端到端检测；2026 版把 RMSNorm 回顾放在这一讲开头 |
| L10 视频 | Video ViT 把时空 patch 当 token；因 `O((THW)²)` 太贵，发展出因式分解注意力 / 池化 / video MAE |
| **L12 自监督** | **MAE 遮 75% patch、DINO 的 `[CLS]` attention、CLIP 的图像编码器**，全都建立在 ViT 的 patch 机制上；没有第 8 讲就没有第 12 讲 |
| L14 扩散 / L16 VLM | DiT 类扩散骨干用 Transformer；LLaVA 把图片 patch token 拼进 LLM、Flamingo 用 cross-attention 接图像 —— 都是本讲算子的复用 |
| 作业 | 2026 A3 Q1：**Transformer Captioning**（把 A2 的 RNN 换成 Transformer）；section 5 附 Colab 练习 |

**一句话**：第 8 讲之后，整门课的「编码器」几乎都换成了 ViT / Transformer，第 4–7 讲的 CNN + RNN 变成了理解它们的历史背景与对照物。

---

## 14. 一页速查表

```
【动机】  RNN seq2seq 把整句压成一个向量 c → attention 让 decoder 每步回看所有 encoder 状态

【通用 attention】
  K = XW_K [N_X×D_Q]   V = XW_V [N_X×D_V]
  E = QKᵀ/√D_Q [N_Q×N_X]      （除 √D_Q 防 softmax 饱和 → 梯度消失）
  A = softmax(E, dim=1)        （逐行归一化）
  Y = AV [N_Q×D_V]            Yᵢ = Σⱼ A_ij Vⱼ
  cross-attn：Q 与 X 不同来源 ｜ self-attn：Q = XW_Q
  实现：[Q K V] = X[W_Q W_K W_V]（fused）

【self-attention 形状】 X[N×D] → Q/K/V[N×D] → E[N×N] → A[N×N] → Y[N×D]

【四性质】 ① 排列等变 F(σX)=σF(X) → 位置编码 / RoPE
          ② mask 设 −∞ → 因果语言模型（ViT 不 mask）
          ③ H 个 head 并行 → 拼接再投影回 D
          ④ 4 次矩阵乘；瓶颈 H×N×N（N=100K, H=64 ≈ 1.192 TB）→ Flash Attention

【三种方式】 RNN：有序序列 / O(N) / 不可并行
            卷积：N 维网格 / 可并行 / 长距离要叠层
            Self-attn：向量集合 / 一层全局 / 可并行 / O(N²) 计算

【Transformer block】 MHA → 残差+LayerNorm → MLP(D→4D→D，逐向量) → 残差+LayerNorm
           6 次矩阵乘；attention 是唯一跨向量交流通道

【ViT】 224×224×3 → 196 个 16×16×3 patch（768 维）→ 线性投影到 D → 加 2D 位置编码
       → 不 mask → 平均池化（原论文用 [CLS]）→ 线性 D→C
       ★ 展平+投影 ≡ 16×16 / stride 16 / 3→D 的卷积

【2026 新增·录像没有】 RoPE · QK-Norm · Flash Attention · Pre-Norm · SwiGLU(H=8D/3) · MoE
```

---

## 15. 高频自测清单（17 题，附答案）

**Q1｜RNN seq2seq 的瓶颈是什么？Bahdanau attention 怎么解决？**
> Encoder 读完整句只交出最后一个隐藏状态 `c`，长句信息全挤进一个固定向量。解法：decoder 每步用 `s_{t−1}` 与所有 `hᵢ` 算对齐分数 `e_{t,i}` → softmax 得 `a_{t,i}` → 加权和得该步专属 `c_t`；权重还能可视化为对齐图。

**Q2｜用一句话解释 Q / K / V 的分工，以及为什么 K 与 V 要分开。**
> Query 是「我在找什么」，Key 是「用来匹配的索引」，Value 是「匹配后被取回的内容」（搜索引擎类比）。分开让网络学到两套表示：一套优化相似度计算，一套优化输出内容，表达能力更强。

**Q3｜默写通用 attention 的计算与每一步形状。**
> 见第 4.2 节：`K=XW_K [N_X×D_Q]`、`V=XW_V [N_X×D_V]`、`E=QKᵀ/√D_Q [N_Q×N_X]`、`A=softmax(E,dim=1)`、`Y=AV [N_Q×D_V]`。

**Q4｜为什么要除以 `√D_Q`？**
> 维度大时点积量级随 `D_Q` 增长，softmax 进入饱和区、梯度趋近 0；除以 `√D_Q` 把方差稳定在约 1，保证训练可收敛。

**Q5｜cross-attention 与 self-attention 的区别？举一个课程里出现过的 cross-attention 例子。**
> cross 的 query 与数据向量来自不同来源；self 的 `Q = XW_Q` 也来自同一组输入。例子：第 3.2 节 decoder 查 encoder；第 16 讲 Flamingo 的文字 token 通过 gated cross-attention 查图像特征。

**Q6｜默写 self-attention 的完整形状链，并说明为什么它「一层就有全局感受野」。**
> `X[N×D] → Q/K/V[N×D] → E[N×N] → A[N×N] → Y[N×D]`；`Yᵢ = Σⱼ A_ij Vⱼ` 对**所有 j** 求和，所以每个输出位置都直接聚合了全部 N 个输入的信息，无需像 CNN 那样叠层扩大感受野。

**Q7｜什么是排列等变？为什么它既是优点又是问题？怎么补救？**
> `F(σ(X)) = σ(F(X))`：打乱输入，输出以同样方式打乱，其他不变。优点是天生适合处理集合；问题是分不出「狗咬人」和「人咬狗」。补救：加位置编码（固定函数或可学 lookup），或 RoPE 旋转编码（2026 新增）。

**Q8｜masked self-attention 具体怎么实现？LLM 与 ViT 各用不用？**
> 把禁止位置的相似度置 `−∞`，softmax 后权重为 0。**LLM 必须加**（因果掩码，防偷看未来 token）；**ViT 不加**（所有 patch 互相可见）。

**Q9｜multi-head 的做法与作用？为什么几乎不增加串行开销？**
> 并行跑 H 份独立 self-attention（各自投影矩阵），输出拼接后线性投影回 D；不同 head 可关注不同关系子空间。全部可用批量矩阵乘实现，因此并行度高。

**Q10｜「整层只有 4 次矩阵乘法」是哪四次？瓶颈在哪？如何解决？**
> ①QKV 投影 ②QKᵀ 相似度 ③AV 加权和 ④输出投影。瓶颈是 ② 产生的 `H×N×N` 注意力矩阵（讲义：N=100K、H=64 约 1.192 TB）。Flash Attention 把 ②③ 融合计算、不物化完整矩阵（2026 讲义内容，录像未讲）。

**Q11｜填三种序列处理方式的对照表，并解释「ViT 比 CNN 更吃数据」。**
> RNN：有序序列 / O(N) / 不可并行；卷积：网格 / 可并行 / 长距离要叠层；self-attention：向量集合 / 一层全局 / 可并行 / O(N²)。ViT 归纳偏置弱，局部性与顺序都得从数据里学（CNN 已写死在架构里），因此需要更多数据。

**Q12｜画出一个 Transformer block，并说明「唯一交流通道」是什么意思。**
> MHA → 残差 + LayerNorm → MLP(`D→4D→D`) → 残差 + LayerNorm。self-attention 是唯一**跨位置**交换信息的操作；LayerNorm 与 MLP 都是逐向量独立计算，不交换信息。

**Q13｜复述 ViT 的六步流程，并说明「展平 + 线性投影等价于什么」。**
> `224×224×3` → 196 个 `16×16×3` patch → 展平 768 维线性投影到 D → 加 2D 位置编码 → **不 mask** → 平均池化后线性 `D→C` 分类。等价于一**个 `16×16`、`stride=16`、`3→D` 通道的卷积**。讲义用平均池化，原论文用 `[CLS]` token。

**Q14｜说出 2026 讲义新增而 2025 录像没有的内容，并各用一句话解释两个。**
> RoPE、QK-Norm、Flash Attention、Pre-Norm、SwiGLU、MoE（另：2025 版有 RMSNorm，2026 移到第 9 讲）。例：**Pre-Norm** 把 LayerNorm 移进残差分支内，让模型容易学出恒等函数、深层更稳；**MoE** 每个 block 学 E 组 MLP、每 token 只路由到 A 组，参数量变 E 倍而计算量只 ∝ A，用稀疏激活换规模。
**Q15｜Flash Attention 为什么能处理极长的 N？它改变注意力结果吗？**
> 标准实现要把 `N×N` 注意力矩阵物化到显存（讲义例 `N=100K、H=64` 约 1.192 TB）；Flash Attention 把 QKᵀ 与 AV 两步**融合**计算、按块流式处理，不保存完整矩阵，内存降到 O(N)。它只改计算顺序，**数学结果与标准 attention 等价**，不是近似方法。

**Q16｜LayerNorm 与 BatchNorm 的关键差异？为什么 Transformer 用前者？**
> BN 逐通道、跨 batch 算统计量，依赖 batch 大小、对变长序列别扭；LN 对**每个向量自己**的所有维度算统计量，不跨 batch、不跨位置。Transformer 的 token 数与 batch 都可变，LN 天然适配（第 6 讲对比过 BN）。

**Q17｜从「ViT 第一层 = 16×16 stride16 卷积」解释为什么 ViT 比 CNN 更吃数据。**
> 这个等价说明 ViT 把「局部性 / 平移等变」的归纳偏置**只放在第一层**（patch 嵌入），之后 self-attention 不假设局部也不假设顺序，都得从数据里学；CNN 则把局部性与等变性写进了每一层。所以 ViT 大数据上更强、小数据上更易过拟合。

---

## 16. 官方资源与论文清单

- 讲义（2026，124 页）：https://cs231n.stanford.edu/slides/2026/lecture_8.pdf
- 讲义（2025）：https://cs231n.stanford.edu/slides/2025/lecture_8.pdf
- Section 5《RNNs & Transformers》复习讲义（2026）：https://cs231n.stanford.edu/slides/2026/section_5.pdf ｜（2025）：https://cs231n.stanford.edu/slides/2025/section_5.pdf
- 课表：https://cs231n.stanford.edu/schedule.html ｜ 2025：https://cs231n.stanford.edu/2025/schedule.html
- 2025 公开录像：https://www.youtube.com/watch?v=RQowiOF_FvQ
- Section 5 配套 Colab：https://colab.research.google.com/drive/1mC5CWwekbZ2NrYv6Zfpuv55z8DuOZXVP
- **课表建议阅读**：Vaswani et al. 2017, *Attention Is All You Need*, arXiv:1706.03762；Lilian Weng《Attention? Attention!》 https://lilianweng.github.io/posts/2018-06-24/attention/；Jay Alammar《The Illustrated Transformer》 http://jalammar.github.io/illustrated-transformer/；Dosovitskiy et al. 2021, *An Image is Worth 16x16 Words (ViT)*, arXiv:2010.11929
- Bahdanau, Cho & Bengio 2015, arXiv:1409.0473（attention 起源）
- Su et al. 2021, RoPE, arXiv:2104.09864 ｜ Dao et al. 2022, FlashAttention, arXiv:2205.14135
- Shazeer 2020, SwiGLU, arXiv:2002.05202 ｜ Shazeer et al. 2017, MoE, arXiv:1701.06538
- 2026 作业 A3（Q1 Transformer Captioning）：https://cs231n.github.io/assignments2026/assignment3/

---

## 17. 准确性边界与版本差异

### 17.1 必写声明与口径差异

1. **本笔记不是逐字稿**：B 站该分 P 无公开字幕。内容依据 ① 视频元信息（P8，3991 s）② 与 Stanford Online 2025 Lecture 8 录像（1:06:31，Justin Johnson）的时长与主题比对 ③ 2025 / 2026 两版官方课表（大纲均为 Self-Attention / Transformers）④ 2026 版讲义（124 页）与 section 5 复习讲义的公开逐页解读 ⑤ 2025 录像字幕的概念核对 ⑥ 原论文与 Justin Johnson 公开授课材料中的公式口径。
2. **版本差异**：2026 讲义比 2025 多 RoPE、QK-Norm 两页，末尾新增「2017 年后四个改动」；2025 版有 RMSNorm 页、2026 版移到第 9 讲。2025 录像字幕**没有** RoPE、QK-Norm、Flash Attention、Pre-Norm、SwiGLU、MoE，也没有 `224×224 / 16×16` 的具体数字例子。本笔记第 1–10 节为两版与录像共有的主干，第 11 节单列 2026 新增内容并标注。
3. **`O(N)` 内存的口径**：讲义对照表写 self-attention 为 `O(N²)` 计算、`O(N)` 内存；后者对应不物化完整注意力矩阵的实现（逐行 / Flash Attention）。标准实现保存 `N×N` 的 A 时内存为 `O(N²)`，笔记第 7 节已加注。
4. **ViT 分类头的口径**：课程讲义用**平均池化**，ViT 原论文用可学习 **`[CLS]` token**，两种都存在；第 12 讲 MAE / DINO 沿用 `[CLS]` 体系。
5. **数字口径**：`N=100K, H=64 → 约 1.192 TB` 为讲义举例（对应 fp16 量级估算），用于说明瓶颈而非精确计算；`224²/16² = 196 patch`、`768 = 16×16×3`、`D→4D→D`、`H = 8D/3` 为课程与论文标准数字。
6. **作业提示**：A3 Q1 用 Transformer 替换 A2 的 RNN 做 image captioning；实现细节以当年作业说明与起始代码为准。


### 17.2 三方版本差异清单（本讲最关键）

| 内容 | 课表（2025 / 2026 大纲） | 2025 录像 P8（1:06:31） | 讲义 `lecture_8.pdf` | 本笔记 |
|---|---|---|---|---|
| RNN 翻译与 attention 动机 | ✅ Self-Attention / Transformers | ✅ 字幕有 | ✅ 两版共有 | §3 |
| QKV 计算 / 形状 / `√D_Q` / 排列等变 | ✅ | ✅ 字幕有 | ✅ 两版共有 | §4–§6 |
| mask / multi-head / 四次矩阵乘 / 复杂度 | ✅ | ✅ 字幕有 | ✅ 两版共有 | §6 |
| Transformer block | ✅ | ✅ 字幕有 | ✅ 两版共有 | §8 |
| ViT / patch / `224² / 16²` | ✅ | ✅ 字幕有 ViT 概述 | ✅ 两版共有 | §10 |
| **RoPE / QK-Norm** | ❌ | ❌ 字幕无 | ✅ **2026 新增 2 页** | §6.1、§11 |
| **Pre-Norm / SwiGLU / MoE / Flash Attention** | ❌ | ❌ 字幕无 | ✅ 2026 新增（RMSNorm 在 2025 版，2026 移到 L9） | §11 |
| **具体数字 `1.192 TB` / `196 patch` / `H=8D/3`** | ❌ | ❌ | 讲义举例或论文 | 标「讲义举例」「论文口径」 |

**年份差异**：用户给定的 **2025 课表日期为 04/24（L8）**；2026 官方课表为 **04/23（L8）**，大纲同为 Self-Attention / Transformers。**日期按用户给定的 2025 口径填写**，此处仅注明两年不同。

### 17.3 数字来源分层（不把话说满）

| 层级 | 例子 |
|---|---|
| **A. 官方直接核实** | P8 时长 3991 s、课表大纲、讲义链接格式、2026 版 124 页 |
| **B. 字幕 / 解读核对** | 2025 录像字幕的概念清单（无 RoPE 等）、2026 新增页位置 |
| **C. 经典论文 / 教材** | `√D_Q` 缩放、`196 patch`、`768=16×16×3`、`D→4D→D`、`H=8D/3`、MoE 稀疏激活 |
| **D. 讲义举例** | `N=100K、H=64 → 约 1.192 TB`（量级估算，非精确值） |
| **E. 本轮补充（可自算复核）** | §2 全讲地图、§12 坑 9–15、§15 Q15–Q17 —— 体系化整理，非讲义逐字内容 |


---

*整理时间：2026-11-14 初稿 ｜ 2026-11-25 按 L13/L14 标准补齐 ｜ 同一系列：L4 神经网络与反向传播、L5 基于 CNN 的图像分类、L6 CNN 架构、L8 注意力与 Transformer、L12 自监督学习、L16 视觉与语言*
