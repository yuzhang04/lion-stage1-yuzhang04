# CS231n 第 13 讲｜生成模型（一）：自回归 / VAE / GAN（完整 · 直白）

> 配套视频：B 站 `BV1YJ3PzLEiW` P13「13.Lecture 13 生成模型（一）」
> 整理口径：**完整**（覆盖课表全部子题 + 讲义细节 + 常考补充）、**直白**（先说人话，再给公式与数字）

---

## 0. 元信息与核实结果

| 项目 | 内容 |
|---|---|
| B 站分 P | P13「13.Lecture 13 生成模型（一）」 |
| 时长 | **4351 s = 1:12:31** |
| 官方对应 | Stanford CS231n Spring 2025 Lecture 13「Generative Models 1」（05/15） |
| 讲者 | **Justin Johnson**（University of Michigan / FAIR） |
| 时长比对 | Stanford Online 公开录像标注 **1:12:30**，与 P13 的 1:12:31 **逐秒吻合**，可确认为同一场录像（quidproquo 依字幕核对，2026-10-10） |
| 官方讲义 | [2026 版 lecture_13.pdf](https://cs231n.stanford.edu/slides/2026/lecture_13.pdf)／[2025 版 lecture_13.pdf](https://cs231n.stanford.edu/slides/2025/lecture_13.pdf)。**ELBO 推导在讲义 slides 92–103**；自回归在 slides 约 55–60；分类树 / 判别式-生成式在 slides 约 35–47、113–115（页码来自 quidproquo 逐页解读，非逐页下载 PDF 校验） |
| 课表大纲 | ① **Variational Autoencoders** ② **Generative Adversarial Network** ③ **Autoregressive Models** |
| 建议阅读 | [Blog: ELBO — What & Why](https://yunfanj.com/blog/2021/01/11/ELBO.html)（课表指定）；Kingma & Welling 2013、Goodfellow et al. 2014、van den Oord PixelRNN/PixelCNN、Radford DCGAN、Karras StyleGAN |
| 作业 | **Assignment 3 于本讲放出（05/15）**；A3 的生成模型题是 Q3 的 DDPM，**没有 VAE / GAN 编程题** |

### ⚠️ 本讲最大的一个落差（先说清楚，免得白找）

**课表把 GAN 列在 L13，但 2025 录像 L13 几乎没讲 GAN；GAN 实际在 L14 讲。**

- quidproquo 依 YouTube 官方录像字幕核对（2026-10-10）：Spring 2025 L13 字幕里有「生成式 vs 判别式、density 与最大似然、chain rule、VAE 与 ELBO」，**GAN 只出现 2 次**，且没有出现 discriminator、StyleGAN、DCGAN 等字样。
- 2025 / 2026 两版讲义都把 **GAN 的幻灯片放在 `lecture_14.pdf` 的 slides 8–35**，也就是「下一讲开头」；`lecture_13.pdf` 只装自回归与 VAE。
- 2025 录像 L14（P14）字幕里才出现 GAN、discriminator、StyleGAN，随后接 rectified flow / diffusion。
- 因此本笔记的处理与样板 L9 一致：**第 3–8 节 = P13 录像 + `lecture_13.pdf` 的实际内容**（主干）；**第 9–10 节的 GAN = 课表列在 L13、但录像挪到 L14、幻灯片也在 `lecture_14.pdf` 的内容**，按经典材料与两版讲义补全，明确标注来源；**第 10.3 节的 WGAN / FID / IS = 讲义与录像都没有、纯为应试面试补的「补充内容」**。

> 一句话记：**「课表按主题分，录像按时间分，讲义按文件分」——三者对不上，是本讲最容易踩的坑。**

---

## 1. 一句话讲完

前面十二讲都在问「这张图是什么 / 里面有什么」，模型学的是一个 **$p(y \mid x)$**：给定图，给一个答案。
第 13 讲把问题翻过来：**不给答案，只给一堆图，让模型学会「什么样的图才像一张真图」，然后自己画出新的图**——也就是去建模 **$p(x)$**，或者至少能从 $p(x)$ 里采样。

结构上的一句话：**按「能不能算出 $p(x)$」分成两条路**。算得出的用链式法则硬算（自回归，精确但慢）；算不出的退一步优化它的下界（VAE，稳但糊）；干脆不算、只保证能采样（GAN，清晰但不稳）。三条路分别对应课表三个子题，第 14 讲的扩散模型是第四条路。

---

## 2. 全讲地图

```
【开场】判别式 p(y|x) ── 生成式 p(x) ── 条件生成 p(x|y)
        │  概率质量固定：∫p(x)dx = 1，所有图像互相抢概率
        │  条件生成 = 把 y 喂进哪里？（AR 加条件分布 / VAE 两端加 /
        │  GAN 吃 (z,y) 与 (x,y) / 扩散 cross-attn）→ §3.1
        ↓
┌─ 分类树（Goodfellow 2017）────────────────────────────┐
│  显式密度 Explicit  → 可解 Tractable：自回归 AR         │
│                    → 近似 Approximate：VAE（ELBO）     │
│  隐式密度 Implicit  → 直接 Direct：GAN（一次前向采样）  │
│                    → 间接 Indirect：扩散（迭代采样）L14 │
└──────────────────────────────────────────────────────┘
        ↓
┌─ 机制一：自回归（P13 主干）───────────────────────────┐
│  p(x)=∏ p(x_i | x_<i) → MLE → 逐步交叉熵              │
│  PixelCNN：掩码卷积并行训练、256 路 softmax、采样极慢  │
│  训练 1 次前向（全并行）vs 采样 T 次（串行）→ §5.3.1 │
└──────────────────────────────────────────────────────┘
        ↓
┌─ 机制二：VAE（P13 主干，slides 75–112）───────────────┐
│  普通 AE 不能生成 → 强制 z~N(0,I)                      │
│  后验 p(z|x) 不可解 → 用 q_φ(z|x) 逼近 → ELBO 三项    │
│  重参数化 z=μ+σ⊙ε → KL 闭式解 → 重建/先验拔河        │
│  生成 z~N(0,I) → 解码一次；潜空间可插值可解缠          │
└──────────────────────────────────────────────────────┘
        ↓
┌─ 机制三：GAN（课表列 L13，实际在 L14 / lecture_14.pdf）┐
│  min_G max_D V(D,G) → D*=p_data/(p_data+p_g)          │
│  → C(G)=2·JSD−2log2 → p_g=p_data 时最优               │
│  交替训练 / 非饱和损失 / DCGAN / StyleGAN / mode collapse│
│  训练循环：D 步(detach) → G 步(冻结 D) → §9.3          │
└──────────────────────────────────────────────────────┘
        ↓
暗线：三类模型在「样本质量 / 似然 / 训练稳定性 / 采样速度」上
      各让一步，没有赢家 → L14 扩散模型把 VAE+GAN+AR 都收编成零件。
另一条暗线：似然怎么读 —— bpd = NLL/(D·ln2)，均匀上界 8.00 → §10.4
```

---

## 3. 判别式 vs 生成式 vs 条件生成：概率质量是固定预算

**直白解释**：判别式模型只学「这张图 → 标签」的边界，它根本不关心「一张图长什么样才算合理」；生成式模型要给**每一张可能的图**打分，而且所有分数加起来（积分）必须正好等于 1，所以「抬高一张图的概率，就必然压低别的图」——这叫**概率质量是固定预算**。这也解释了为什么生成模型能做异常检测：不合理的图会被打到接近 0 的概率。

**公式**：

| 类型 | 建模对象 | 能做的事 |
|---|---|---|
| 判别式 Discriminative | $p(y \mid x)$ | 分类、检测、分割（前 12 讲全部） |
| 生成式 Generative | $p(x)$，满足 $\int p(x)\,dx = 1$ | 采样、密度估计、异常检测、无标签特征学习 |
| 条件生成 Conditional | $p(x \mid y)$ | 按类别 / 文字 / 另一张图可控生成（最实用） |

三者由贝叶斯公式连起来：$p(x \mid y) = \dfrac{p(y \mid x)\,p(x)}{p(y)}$。理论上「生成模型 + 类别先验」能拼出判别模型，但**工程上没人这么干**——两个近似误差会相乘，条件生成模型基本都是端到端直接训的。

**具体数字 / 手算**：一张 $32\times32\times3$ 的图有 $256^{3072}$ 种可能取值，远多于可观测样本数，所以「给每种图打分」只能靠结构性假设（链式分解 / 低维 latent / 对抗判别），不能靠查表。这也是整讲所有方法都必须「共享参数」的根本原因。

**用途对照**：

| 场景 | 用哪类 | 为什么 |
|---|---|---|
| 输出有唯一答案（分类、检测） | 判别式 | 只需拟合边界，最简单 |
| 输出本身有歧义（语言续写、文生图、补洞） | 条件生成 | 要建模「一整个分布」而不是一个点 |
| 无标签预训练、离群点检测 | 生成式 | 不需要 $y$ |

### 3.1 条件生成 $p(x\mid y)$：三类模型分别把条件加在哪

**直白解释**：无条件生成是「凭 $z$ 随机画」；条件生成是「你说要什么，它就画什么」。三种模型加条件的方式不同，但本质都是**把条件 $y$ 喂进某个位置**。

| 模型 | 条件从哪进 | 数学形式 | 典型例子 |
|---|---|---|---|
| 自回归 | 拼进**每个**条件分布 | $p(x\mid y)=\prod_i p(x_i\mid x_{<i},\,y)$ | class-conditional PixelCNN |
| VAE | encoder / decoder **都**加条件通道 | $q_\phi(z\mid x,y)$、$p_\theta(x\mid z,y)$ | CVAE |
| GAN | 生成器吃 $(z,y)$，判别器吃 $(x,y)$ | $G(z,y)$、$D(x,y)$ | cGAN、Pix2Pix（补洞） |
| 扩散（L14） | cross-attention 注入 | $p_\theta(x_t\mid t,\,c(y))$ | LDM 文生图 |

**维度校验（class-conditional PixelCNN）**：$y$ 是类别 id → embedding 成 $e\in\mathbb{R}^{d}$（如 $d=64$）→ 广播加到每像素的条件特征上；或直接把 $y$ 的 one-hot 当额外通道拼进输入张量（$x\in\mathbb{R}^{H\times W\times3}$ 变成 $\mathbb{R}^{H\times W\times4}$）。

**手算 / 直觉**：条件生成不改变「所有图的概率加起来 = 1」这条约束，只是把这份预算**按 $y$ 分组**：$\sum_y\int p(x\mid y)p(y)\,dx = 1$。所以 classifier-free guidance（L14）之所以有效，是因为它把「有条件」和「无条件」两个分布**外插**，而不是凭空造出概率质量。

**关键区别**：无条件模型 $p(x)$ 只能生成「训练集那种东西」；条件模型 $p(x\mid y)$ 才有可控性。L14 的 CFG 与 Stable Diffusion 的 prompt，全都是这一行的延续（见 §15 衔接表）。

> L12 自监督的补洞（inpainting）任务里用到了对抗损失，但 GAN 的minmax 目标要到本讲（严格说是 L14 录像）才讲清 —— 见第 15 节衔接表。

---

## 4. 生成模型分类树：两条轴，四个格子

**直白解释**：Goodfellow 2017 那棵树按一个问题切：**「你到底能不能把 $p(x)$ 这个数算出来？」** 能算的叫显式密度，不能算、只会「吐样本」的叫隐式密度。显式里再分「精确算」和「只算下界」；隐式里再分「一次前向就出图」和「要反复迭代才出图」。

**公式 / 结构**：

```
生成模型
├── 显式密度 Explicit（能给出 p(x)）
│   ├── 可解 Tractable     → 自回归 AR：p(x)=∏_i p(x_i|x_<i)  ← L13
│   └── 近似 Approximate   → VAE：最大化 ELBO 下界            ← L13
└── 隐式密度 Implicit（只能采样）
    ├── 直接 Direct        → GAN：x = G(z)，一次前向            ← 课表 L13 / 实际 L14
    └── 间接 Indirect      → 扩散：去噪 T 次                   ← L14
```

**四个格子的关键差异**（这张表是整讲的骨架）：

| 格子 | 代表 | 能否算 $p(x)$ | 采样方式 | 训练目标 |
|---|---|---|---|---|
| 显式·可解 | PixelCNN | **能，精确** | 逐步生成（慢） | 精确 $\log p(x)$（MLE） |
| 显式·近似 | VAE | 只能算下界 | $z\sim N(0,I)$ → 解码一次 | ELBO |
| 隐式·直接 | GAN | **不能** | $z$ → 一次前向（快） | 极小极大博弈 |
| 隐式·间接 | 扩散（L14） | 不能 | 从噪声迭代去噪（最慢） | 去噪 MSE / 变分下界 |

**具体数字**：L13 的分类树在讲义约 slides 35–47、113–115；扩散是树里最后一格，讲义用一句「iterative procedure to approximate samples」预告 L14。

---

## 5. 机制一 · 自回归模型与 PixelCNN（P13 主干）

### 5.1 链式法则把高维难题拆成一串「预测下一个」

**直白解释**：不用一口气猜整张图，改成「一个像素一个像素地猜，每次都看前面已经猜出来的所有像素」。这样「给整张图打分」就变成「做一大堆简单的下一个词预测」，正好是第 7 讲 RNN / 第 8 讲 Transformer 的老本行。

**公式**：

$$p(x) \;=\; \prod_{i=1}^{T} p(x_i \mid x_1,\dots,x_{i-1}) \;=\; \prod_{i=1}^{T} p(x_i \mid x_{<i})$$

取对数后 $\log p(x) = \sum_{i=1}^{T}\log p(x_i \mid x_{<i})$，即 **MLE = 逐位置交叉熵之和**。每个条件分布由共享参数的网络输出，训练时所有位置可并行算损失（teacher forcing）。

**具体数字 / 手算**：把 $32\times32$ RGB 按 raster 顺序展平，$T = 32\times32\times3 = 3072$ 个 subpixel。若每个 subpixel 是 8-bit 整数，输出是 **256 路 softmax**，单步交叉熵最大 $\ln 256 \approx 5.545$ nats；整张图的 NLL 上界约 $3072\times5.545 \approx 1.70\times10^4$ nats。

### 5.2 PixelCNN：掩码卷积

**直白解释**：RNN 版本（PixelRNN）逐步算，训练慢；PixelCNN 用**掩码卷积**把「看不到未来像素」这条约束直接焊在卷积核里，于是训练时整张图一次前向就能算出所有位置的条件分布，**训练可并行、采样仍串行**。

| 掩码 | 用在 | 作用 |
|---|---|---|
| **Mask A** | 第一层（论文用 $7\times7$） | 屏蔽「当前像素自己」，否则会抄答案 |
| **Mask B** | 后续所有层（$3\times3$） | 允许「当前像素里已经生成的颜色通道」通过 |

RGB 还要再切一刀因果顺序：**R → G → B**，即 $p(x_{i,G}\mid x_{<i}, x_{i,R})$、$p(x_{i,B}\mid x_{<i}, x_{i,R}, x_{i,G})$。特征通道逻辑上分 3 组，输出张量形状 $[256\times3,\, H,\, W]$。

**为什么是 256 类而不是回归一个数**：边缘像素可能「很暗」或「很亮」，但几乎不会是中间灰。用 L2 回归会把这种多峰分布压成模糊的平均值；256 路 softmax 能保留多峰（这一条 CS231n 讲义与 stevengong 笔记都强调）。

**维度校验**：输入 $x\in\mathbb{R}^{H\times W\times 3}$；网络输出 logits $\in\mathbb{R}^{H\times W\times 3\times 256}$；loss = `cross_entropy(logits, 离散像素值)`，标量。

### 5.3 死穴：逐像素采样太慢

| 分辨率 | subpixel 数 $T$ | 生成需要的前向次数 |
|---|---|---|
| $32\times32$ RGB | 3,072 | 3,072 |
| $256\times256$ RGB | 196,608 ≈ 200 K | ≈ 20 万 |
| $1024\times1024$ RGB | 3,145,728 ≈ 3 M | ≈ 300 万 |

**手算**：即使每次前向只要 1 ms，$1024^2$ 的图也要 $3.15\times10^6 \times 10^{-3}\,\text{s} \approx 52$ 分钟一张。这正是讲义命名的 pain point：**"Too slow on raw pixels"**。现代解法（VQ-VAE + AR、ImageGPT、MaskGIT、Parti）都先把图压成离散 token，把序列长度缩短 100–1000 倍 —— L14 结尾「自回归在离散 latent 上回归」会回收这条线。

### 5.3.1 采样流程：训练能并行，采样只能串行

**直白解释**：训练时你手上有**整张真图**当答案，可以一次性把所有位置的「下一个该是什么」全算出来；采样时你手上只有「已经画好的前半张」，必须一步步往后推。

训练一步（伪代码）：

```
# 训练：全图并行，一次前向
logits = net(x_full)                     # [B, 3, 256, H, W]
loss   = cross_entropy(logits, x_full)   # 所有位置同时算
```

采样一步（伪代码）：

```
# 采样：逐位置串行
canvas = zeros(B, H, W, 3)
for i in range(H * W * 3):               # 32x32 RGB -> 3072 次循环
    logits  = net(canvas, mask=i)        # 只喂已生成的像素
    canvas[..., i] = sample(logits[..., i])   # 从 256 路 softmax 采一个
```

| | 训练 | 采样 |
|---|---|---|
| 输入 | 整张真图（ground truth） | 只有已生成的前缀 |
| 前向次数 | **1 次**（全图并行） | **$T$ 次**（$T=3072$） |
| 损失 | 所有位置的交叉熵一次算完 | 无损失，只采样 |
| 速度 | 快 | 慢（$T$ 的量级） |

**为什么训练能并行而采样不能**：因果掩码保证第 $i$ 个位置只看得到 $<i$ 的像素，所以训练时把真图整张喂进去，第 $i$ 个位置的预测天然就是「已知真前缀」下的条件分布 —— 这与采样时的条件分布是同一个东西，只是**不用自己随机采**，直接拿真值当前缀，这叫 **teacher forcing**。采样时没有真值可依赖，只能用自己刚采出来的值当下一次的前缀。

**维度校验**：网络输出 `[B, 3, 256, H, W]`（等价写法 `[B, H, W, 3, 256]`）；`cross_entropy` 直接吃 logits，不需要先 softmax。

> 补充（讲义约 slides 55–60 只提了一句）：Gated PixelCNN 用门控激活修掉掩码卷积的 **blind spot（感受野盲区）**；PixelCNN++ 用离散 logistic 混合似然替代 256 路 softmax，在 CIFAR-10 上做到约 **2.92 bits/subpixel**。这些属于「补充内容」，录像未展开。

---

## 6. 从自编码器到 VAE：为什么普通 AE 不能生成

**直白解释**：普通 AE = encoder 把图压成一个向量 $z$，decoder 把 $z$ 还原成图，损失是重建误差。它学的是「压缩」，不是「分布」——你不知道 $z$ 空间里哪些点能解码出有意义的图，随便采一个 $z$ 大概率出垃圾。VAE 的补丁只有一句：**强制所有 $z$ 都来自一个已知分布（标准高斯）**，于是生成时只要 $z\sim N(0,I)$ 再过一次 decoder 就行。

**公式**：

$$p_\theta(x) = \int p_\theta(x\mid z)\,p(z)\,dz,\qquad p_\theta(z\mid x)=\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}$$

两处都不可解：积分要对所有 $z$ 算 $p(x\mid z)$；后验的分母又含那个算不出的 $p(x)$。VAE 的答案是**再训一个网络** $q_\phi(z\mid x)$（encoder / 摊销推断）去逼近真后验。

| | 普通 AE | VAE |
|---|---|---|
| encoder 输出 | 一个点 $z$ | 分布参数 $\mu(x),\ \log\sigma^2(x)$ |
| 隐空间约束 | 无（可以任意摆） | $q(z\mid x)$ 贴近 $N(0,I)$ |
| 能否采样生成 | ❌ | ✅ |
| 损失 | 重建 | 重建 + KL |

**维度校验（MNIST 常用配置，补充内容）**：$x\in\mathbb{R}^{784}$，$J=20$，encoder 输出 $\mu,\log\sigma^2\in\mathbb{R}^{20}$，$\varepsilon\in\mathbb{R}^{20}$，$z\in\mathbb{R}^{20}$，decoder 输出 $\hat x\in\mathbb{R}^{784}$。

---

## 7. 机制二 · VAE 的 ELBO 推导（讲义 slides 92–103，最该会背的推导）

**直白解释**：目标是最大化 $\log p_\theta(x)$，但它算不出来。做法是先用贝叶斯把 $\log p(x)$ 恒等变形，再把「算不出的那一项」认出来是一个 KL 散度、而 KL 永远 $\ge 0$，于是**丢掉它就得到一个下界**。最大化这个下界，就等于在尽量抬高真正的 $\log p(x)$，同时顺带把 $q_\phi$ 拉近真后验。课表指定阅读的 ELBO 博客开头正是这句话：把不可解的推断问题变成可用梯度求解的优化问题。

**完整推导（三项分解）**：

从贝叶斯出发，分子分母同乘 $q_\phi(z\mid x)$：

$$\log p_\theta(x) = \log\frac{p_\theta(x\mid z)\,p(z)}{p_\theta(z\mid x)} = \log\frac{p_\theta(x\mid z)\,p(z)\,q_\phi(z\mid x)}{p_\theta(z\mid x)\,q_\phi(z\mid x)}$$

左边与 $z$ 无关，所以可以对 $z\sim q_\phi(z\mid x)$ 取期望而值不变；把对数拆开：

$$\log p_\theta(x) \;=\; \underbrace{\mathbb{E}_{z\sim q_\phi}\!\left[\log p_\theta(x\mid z)\right]}_{\text{① 重建项}} \;-\; \underbrace{D_{KL}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right)}_{\text{② 先验项}} \;+\; \underbrace{D_{KL}\!\left(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\right)}_{\text{③ 后验近似项，}\ge 0}$$

| 项 | 名字 | 能不能算 | 在干什么 |
|---|---|---|---|
| ① | 数据重建 | ✅（采样 + 解码） | 让 $x$ 过 encoder/decoder 后能还原 |
| ② | 先验匹配 | ✅（高斯有闭式解） | 让 encoder 输出贴近 $N(0,I)$ |
| ③ | 后验近似 | ❌（含真后验） | 让 $q$ 贴近真后验；恒 $\ge 0$，丢掉 |

因为 ③ $\ge 0$，丢掉即得 **证据下界 ELBO**：

$$\boxed{\ \log p_\theta(x) \;\ge\; \mathbb{E}_{z\sim q_\phi(z\mid x)}\!\left[\log p_\theta(x\mid z)\right] \;-\; D_{KL}\!\left(q_\phi(z\mid x)\,\|\,p(z)\right)\ }$$

训练时最小化它的相反数：$\mathcal{L}(x) = -\mathbb{E}[\log p(x\mid z)] + D_{KL}(q\|p)$ = **重建损失 + KL 正则**。encoder 与 decoder 一起训，$\theta,\phi$ 同时更新。

**为什么重建项在讲义里是 L2**：讲义 slides 89–90 设定 decoder 输出 $x$ 的**均值**、方差固定，于是 $\log p(x\mid z)\propto -\lVert x-\hat x\rVert_2^2$（高斯）；二值图（MNIST）则常用 BCE。这不是随便选的，是「高斯/伯努利似然」的直接后果。

**KL 闭式解与手算**（标准正态先验 + 对角高斯后验，$J$ 维）：

$$D_{KL}\big(\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))\,\|\,\mathcal{N}(0,I)\big) = \frac{1}{2}\sum_{j=1}^{J}\left(\mu_j^2 + \sigma_j^2 - 1 - \ln\sigma_j^2\right) = -\frac{1}{2}\sum_{j=1}^{J}\left(1+\ln\sigma_j^2-\mu_j^2-\sigma_j^2\right)$$

**手算**：$J=2$，$\mu=(0,\,1)$，$\sigma^2=(1,\,0.5)$。
- $j=1$：$\tfrac12(0+1-1-\ln 1)=\tfrac12(0)=0$
- $j=2$：$\tfrac12(1+0.5-1-\ln 0.5)=\tfrac12(0.5+0.6931)=0.5966$
- 合计 $D_{KL}\approx 0.597$ nats。

**再手算一个**：$J=1,\ \mu=2,\ \sigma^2=1$ → $\tfrac12(4+1-1-0)=2$ nats。可见 $\mu$ 偏离 0 会被平方级惩罚；而 $\mu=0,\sigma^2=1$ 时 **KL 恰为 0**，即 encoder 完全躺平到先验 —— 这正是 posterior collapse 的判据。

---

## 8. VAE 工程落地：重参数化、生成、posterior collapse

### 8.1 重参数化技巧（reparameterization trick）

**直白解释**：重建项要对 $z\sim q_\phi$ 取期望，可「从一个分布里采样」这个动作对 $\mu,\sigma$ **不可导**，梯度走到采样节点就断了。办法是把随机性搬出去：不从 $\mathcal{N}(\mu,\sigma^2)$ 采，改从固定的 $\mathcal{N}(0,I)$ 采一个 $\varepsilon$，再用可导的算术把 $\varepsilon$ 变成 $z$。

$$z = \mu_\phi(x) + \sigma_\phi(x)\odot\varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,I)$$

**维度校验**：$\mu,\sigma,\varepsilon,z\in\mathbb{R}^{J}$（同上例 $J=20$）；$\odot$ 逐元素乘。$\varepsilon$ 在反向传播里被当作**外部常数**，所以梯度可顺利流回 $\mu,\sigma$ 再到 encoder 权重。工程上 encoder 通常输出 $\log\sigma^2$（值域 $(-\infty,\infty)$）而不是 $\sigma^2$ 本身，取 $\sigma=\exp(\tfrac12\log\sigma^2)$ 更稳。

**一次训练迭代（讲义 slide 109，四步）**：

| 步 | 操作 | 产出 |
|---|---|---|
| 1 | $x$ 过 encoder | $\mu,\ \log\sigma^2$ |
| 2 | 算先验损失 | 上面那个 KL 闭式解（无需采样） |
| 3 | 采 $\varepsilon\sim N(0,I)$，算 $z=\mu+\sigma\odot\varepsilon$ | 一个可导的具体 $z$ |
| 4 | $z$ 过 decoder 得 $\hat x$，算重建损失 | L2 / BCE |

### 8.2 两个损失在拔河（slide 110，VAE 最重要的张力）

| 损失 | 它想要什么 | 极端后果 |
|---|---|---|
| 重建损失 | $\sigma\to 0$、每个 $x$ 有独一无二的 $\mu$（decoder 能确定还原） | 退化成普通 AE，隐空间出现"空洞" |
| 先验损失 | $\sigma^2=I$、$\mu=0$（encoder 永远输出单位高斯） | **posterior collapse**：$z$ 被 decoder 完全忽略 |
| 训出来的模型 | 两者的**妥协** | 重建偏模糊，但隐空间连续、可插值、可采样 |

> **posterior collapse 判据（补充内容）**：逐维 KL 长期接近 0、$\sigma\approx1$，说明 decoder 太强（尤其文本 VAE / 自回归 decoder）学会不靠 $z$ 也能重建。常见补救：$\beta$-VAE（给 KL 加权重 $\beta$）、KL annealing（训练初期把 KL 权重从 0 慢慢升到 1）、free bits。讲义只讲了「拔河」，这个名词与补救属补充。

### 8.3 生成与解缠（slides 111–112）

生成只需 $z\sim N(0,I)$ → decoder 一次前向。因为先验是**对角**高斯，$z$ 的各维相互独立，单独改动 $z_1$ 或 $z_2$ 会看到某一个语义因素（角度、粗细、表情）在变，讲义称 **disentangling factors of variation**；在 $z_0,z_1$ 之间线性插值能得到平滑过渡的图。

**手算**：$J=2$，$z=(0,0)$ 与 $z'=(1,0)$ 的中点 $z=(0.5,0)$，解码结果应介于两者之间 —— 这是「隐空间连续性」最直观的检验，也是普通 AE 不给保证的性质。

---

## 9. 机制三 · GAN：minmax 目标与 JS 散度（课表列 L13，实际在 L14 / `lecture_14.pdf` slides 8–35）

> **来源标注**：本节按两版讲义的 GAN 幻灯片（slides 8–35）与 Goodfellow 2014 原文补全。P13 **录像未讲**（字幕 GAN 仅 2 次），2025 录像 L14 讲了 GAN 与 StyleGAN。整体作为「课表 L13 子题」写在这里，便于三类范式在同一篇对照。

### 9.1 设定与目标

**直白解释**：GAN 彻底放弃算 $p(x)$。它造一个生成器 $G$ 把简单噪声 $z\sim p(z)$ 变成假图，再造一个判别器 $D$ 当「鉴定师」分辨真图 / 假图；$G$ 的目标是骗过 $D$，$D$ 的目标是别被骗。两个网络交替升级，是一场**军备竞赛**。

$$\min_G\max_D V(D,G) = \mathbb{E}_{x\sim p_{data}}\big[\log D(x)\big] + \mathbb{E}_{z\sim p(z)}\big[\log\big(1-D(G(z))\big)\big]$$

| 角色 | 输入 | 输出 | 优化方向 |
|---|---|---|---|
| $D(x)$ | 一张图 | 「它是真图」的概率 $\in[0,1]$ | 梯度**上升**（真→1，假→0） |
| $G(z)$ | 噪声 $z$ | 一张假图 | 梯度**下降**（让 $D(G(z))\to1$） |

**交替更新**（讲义 slides 19–22）：$D \leftarrow D + \alpha_D \frac{\partial V}{\partial D}$，$G \leftarrow G - \alpha_G \frac{\partial V}{\partial G}$。梯度要从 $D$ 穿过生成的假图回传到 $G$ 的参数，所以是端到端。

### 9.2 最优判别器与 JS 散度（该推导值得自己写一遍）

对固定 $G$，$V$ 对 $D$ 是逐点的一元函数 $a\log y + b\log(1-y)$，在 $y=\frac{a}{a+b}$ 处取最大，故：

$$D_G^*(x) = \frac{p_{data}(x)}{p_{data}(x)+p_G(x)}$$

代回 $V$ 得到生成器面对的「虚拟准则」：

$$C(G)=\max_D V(G,D) = -\log 4 + 2\,D_{JS}\big(p_{data}\,\|\,p_G\big) = 2\,D_{JS} - 2\log 2$$

其中 $D_{JS}(p\|q)=\tfrac12 D_{KL}\!\left(p\|\tfrac{p+q}{2}\right)+\tfrac12 D_{KL}\!\left(q\|\tfrac{p+q}{2}\right)$。因为 $D_{JS}\ge0$，全局最小在 $p_G=p_{data}$ 取得。

**手算 / 数值**：$p_G=p_{data}$ 时 $D^*(x)=\tfrac12$（鉴定师彻底放弃，只能抛硬币），$C(G)=-2\log 2=-\log 4\approx\mathbf{-1.3863}$，此时 $D_{JS}=0$。反过来，若两分布完全不重叠，$D_{JS}=\log 2\approx0.6931$，$C(G)=0$。这两个数是检验推导是否算错的好锚点。

> 讲义的两个 caveat（slides 29）：① 有限容量的网络未必能表示出 $D^*$ 与最优 $G$；② 这个结论只谈「目标函数的最优」，**不保证有限数据下优化过程会收敛到那儿**。

---

## 10. GAN 训练实操与病理

### 9.3 一个 batch 的完整训练循环

**直白解释**：每轮训练是「**先让鉴定师学习辨真假，再让造假者学骗过它**」，两步分开走。

```
for each batch:
    # ---- Step 1: 更新 D（只训练 D）----
    x_real = sample_real(batch)          # 真图
    z      = randn(batch, latent_dim)
    x_fake = G(z).detach()               # 假图；detach 断开对 G 的梯度
    loss_D = BCE(D(x_real), 1) + BCE(D(x_fake), 0)
    loss_D.backward(); opt_D.step()

    # ---- Step 2: 更新 G（只训练 G，D 的参数冻结）----
    z      = randn(batch, latent_dim)
    x_fake = G(z)                        # 这次要梯度穿过 G
    loss_G = BCE(D(x_fake), 1)           # 非饱和形式，见 §10.1
    loss_G.backward(); opt_G.step()
```

**四个必须记住的实现细节**：

| 细节 | 正确做法 | 踩了会怎样 |
|---|---|---|
| **交替而非同时** | D 步与 G 步分开，各自 `opt.step()` | 同时更新会互相抵消，loss 剧烈震荡 |
| **D 步里 `detach()`** | `x_fake = G(z).detach()` | 梯度串进 G，D 步顺手把 G 也改了 |
| **G 步冻结 D 的参数** | 只 `opt_G.step()` | 改了 D 的权重，破坏「固定 D 求最优」的博弈假设 |
| **D 更新 $k$ 次、G 更新 1 次** | Goodfellow 原文常用 $k=1$ | D 太弱 → G 骗得太容易 → 模式坍塌 |

**为什么 D 步要 `detach()`**：D 的损失只想教 D 辨真假，不该顺手改 G。若不 detach，$D(G(z))$ 这条路径会把梯度回传给 G，D 步就变成「D 和 G 一起按 D 的目标走」，博弈结构被破坏 —— 这也是 §10.3「非平稳、超参敏感」的技术根源。

**与理论的对齐**：$D$ 在真图与假图各占一半的混合分布上训练，这恰好对应 §9.2 里 $D^*(x)=\dfrac{p_{data}}{p_{data}+p_G}$ 的形式 —— 判别器学的就是「区分这两个分布」。

### 10.1 早期梯度消失与非饱和损失（slide 25）

**直白解释**：训练一开始 $G$ 很烂，$D$ 一眼识破，于是 $D(G(z))\approx 0$；此时 $\log(1-D(G(z)))$ 的梯度接近 0，$G$ **学不动**。修法是把 $G$ 的目标换成非饱和形式：

$$\text{原始：}\min_G \mathbb{E}\big[\log(1-D(G(z)))\big]\quad\Longrightarrow\quad \text{改：}\min_G \mathbb{E}\big[-\log D(G(z))\big]$$

两者最优解相同，但后者在 $D(G(z))$ 很小时梯度很大。Goodfellow 原文称 "non-saturating heuristic"。

### 10.2 架构与潜空间（slides 31–34）

| 工作 | 年份 | 关键点 |
|---|---|---|
| **DCGAN** | Radford et al., ICLR 2016 | 第一个在非玩具数据上work的 GAN 架构；$G$、$D$ 都是 CNN；用strided conv / 转置卷积、BatchNorm、去掉全连接、LeakyReLU 等一整套约束 |
| **StyleGAN** | Karras et al. | 更复杂的生成器：通过自适应归一化（AdaIN）注入噪声，每层预测与 $x$ 同形的 scale $w$ 与 shift $b$ |
| 潜空间插值 | — | GAN 的 latent 平滑，$\lambda z_0+(1-\lambda)z_1$ 解码出的图过渡自然 |

> 讲义明确写：GAN **在 ViT 流行之前就已经失宠**，主流期约 **2016–2021**（slide 35）。

### 10.3 为什么不稳 / 常见病理（补充内容为主）

| 病理 | 现象 | 原因 / 缓解 |
|---|---|---|
| **无 loss 曲线** | 打印 $V$ 看不出好坏 | $V$ 依赖 $G$、$D$ 相对强弱；不同组合能给出相近的 $V$，不是单变量的质量指标 |
| **Mode collapse** | 只输出少数几种样本（MNIST 只写某一个数字） | $G$ 找到能骗过当前 $D$ 的单一模式；WGAN / minibatch discrimination / unrolled GAN 缓解 |
| 非平稳、超参敏感 | 振荡、不收敛 | 同时 min/max 一个共享目标，本质是找 Nash 均衡而非极小值 |
| 梯度消失 | 见 10.1 | 非饱和损失 |

**评估指标（补充内容，录像与讲义均未讲）**：

$$\text{IS} = \exp\Big(\mathbb{E}_{x}\,\mathrm{KL}\big(p(y\mid x)\,\|\,p(y)\big)\Big)\quad(\text{越大越好，但不测「像不像真实分布」})$$

$$\text{FID} = \lVert\mu_r-\mu_g\rVert_2^2 + \mathrm{Tr}\!\left(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\right)\quad(\text{越小越好})$$

FID 把真图 / 生成图各过 Inception-v3 取 2048 维特征，假设两组特征各服从多元高斯，再算 Fréchet 距离；$\mu,\Sigma\in\mathbb{R}^{2048},\mathbb{R}^{2048\times2048}$。**手算直觉**：若只记住训练集，IS 可以很高但 FID 会露馅，所以现在基本用 FID。**WGAN**（Arjovsky 2017，补充）用 Wasserstein / Earth-Mover 距离替代 JS，好处是分布不重叠时仍给出平滑梯度、显著缓解 mode collapse、且 loss 曲线可用于调参。

### 10.4 似然怎么读：bits per dimension（bpd）

**直白解释**：像素级 NLL 是几千上万 nats 的量级，直接看数字没有意义。除以「每张图有多少个可独立编码的数」再换算成 bit，就得到一个**可跨数据集比较**的数 —— **bpd（bits per dimension）**。

$$\text{bpd} \;=\; \frac{\text{NLL (nats)}}{D\cdot\ln 2},\qquad D = H\times W\times C$$

**手算**（$32\times32$ RGB，$D=3072$）：

| 模型 | NLL (nats) | bpd |
|---|---|---|
| 完全均匀分布（每维 $\ln 256$） | $3072\times5.545=17035$ | **8.00**（理论上界） |
| 3.0 bpd 的模型 | $3.0\times3072\times0.6931=6388$ | **3.00** |
| PixelCNN++（CIFAR-10，见 §5.3 补充） | $2.92\times3072\times0.6931=6218$ | **2.92** |

**为什么上界恰好是 8.00**：每个像素是 8 bit 均匀分布，所以每维就是 8 bit。因此任何模型 bpd 必须 $\le 8$（否则还不如乱猜），而好模型要**远低于 8**（像素间强相关，只猜一半亮度值就基本能猜中 → 约 4）。

**三个指标记一起**：

| 指标 | 测什么 | 方向 | 谁报得出来 |
|---|---|---|---|
| **bpd / NLL** | 似然（分布拟合得多紧） | 越小越好 | AR（精确）、VAE（**只是下界**）、扩散（变分下界）；GAN ❌ |
| **FID** | 生成样本与真样本的分布距离 | 越小越好 | 全部（GAN/扩散更常用） |
| **IS** | 样本的「清晰度 × 多样性」 | 越大越好 | 全部 |

**关键差异**：bpd 是**有偏的**。VAE 报的是 ELBO，天然比 AR 的精确 NLL 大，所以「VAE 的 bpd 5.0 vs AR 的 bpd 3.0」**不能直接说明 VAE 差**，中间隔着一个 ELBO gap（§7 的第三项 $D_{KL}(q_\phi\|p_\theta)$）。GAN 完全报不出似然，只能用 FID / IS。

---

## 11. 一页速查表（公式与关键数字汇总）

| 主题 | 公式 / 记号 | 关键数字 |
|---|---|---|
| 三类建模 | $p(y\mid x)$ / $p(x)$ / $p(x\mid y)$；$\int p(x)dx=1$ | $256^{3072}$ 种 $32^2$ 图 |
| 分类树 | 显式{可解 AR / 近似 VAE}；隐式{直接 GAN / 间接 扩散} | 讲义约 slides 35–47 |
| 自回归 | $p(x)=\prod_i p(x_i\mid x_{<i})$，$\log p=\sum_i \log p(\cdot)$ | $32^2$ RGB → 3072 步；$1024^2$ → ≈3 M 步 |
| PixelCNN | Mask A（$7\times7$ 首层）/ Mask B（$3\times3$）；R→G→B | **256 路 softmax**；$\ln256\approx5.545$ nats |
| VAE 不可解性 | $p(x)=\int p(x\mid z)p(z)dz$；$p(z\mid x)\propto 1/p(x)$ | — |
| ELBO | $\log p(x)\ge \mathbb{E}_q[\log p(x\mid z)]-D_{KL}(q\|p)$ | 讲义 slides 92–103 |
| ELBO 三项 | ①重建 − ②先验 + ③$KL(q\|p(z\mid x))\ge0$ | 丢 ③ 得下界 |
| KL 闭式解 | $\tfrac12\sum_j(\mu_j^2+\sigma_j^2-1-\ln\sigma_j^2)$ | $\mu=(0,1),\sigma^2=(1,0.5)\Rightarrow0.597$ nats |
| 重参数化 | $z=\mu+\sigma\odot\varepsilon,\ \varepsilon\sim N(0,I)$ | slide 109；$\odot$ 逐元素 |
| 生成 | $z\sim N(0,I)$ → decoder 一次 | slide 111；disentangling slide 112 |
| GAN | $\min_G\max_D V=\mathbb{E}[\log D(x)]+\mathbb{E}[\log(1-D(G(z)))]$ | slides 19–22 |
| 最优 D | $D^*=\dfrac{p_{data}}{p_{data}+p_G}$ | $p_G=p_{data}\Rightarrow D^*=1/2$ |
| JS 联系 | $C(G)=2D_{JS}-2\log2=-\log4+2D_{JS}$ | 最优值 $\approx-1.3863$；不重叠 $D_{JS}=\log2$ |
| 非饱和 G | $\min -\log D(G(z))$ | slide 25 |
| FID / IS | 见第 10.3 节 | Inception 2048 维特征 |
| 年份 | VAE 2013、GAN 2014、PixelRNN/PixelCNN 2016、DCGAN 2016、WGAN 2017、StyleGAN 2019 | GAN 主流 2016–2021 |
| 条件生成 | AR 加进条件分布 / VAE 编码解码都加 / GAN 吃 $(z,y)$ 与 $(x,y)$ | 见 §3.1 |
| 训练并行性 | AR 训练 1 次前向、采样 $T$ 次；teacher forcing | 见 §5.3.1 |
| GAN 训练循环 | D 步（`detach`）→ G 步（冻结 D），交替更新 | 见 §9.3 |
| bpd | $\text{NLL}/(D\ln2)$；均匀上界 **8.00**，CIFAR-10 PixelCNN++ **2.92** | 越小越好；GAN 报不出 |

---

## 12. 横向对照表（四类生成模型，L13 三类 + L14 扩散）

| 维度 | 自回归 AR（PixelCNN） | VAE | GAN | 扩散（L14） |
|---|---|---|---|---|
| 优化目标 | 精确 $\log p(x)$（链式法则） | ELBO，$\log p(x)$ 的下界 | 判别器极小极大博弈 | 去噪 MSE / 变分下界 |
| 能否算 $p(x)$ | **能，精确** | 只能算近似下界 | **不能** | 不能（有 ELBO 解释） |
| 采样方式 | 逐步生成 | 采 $z$、解码**一次** | 采 $z$、生成**一次** | 从噪声迭代去噪 T 次 |
| 采样速度 | **最慢**（逐像素） | 快 | **最快** | 慢（约 1000 步，DDIM 可压到 50） |
| 样本质量 | 清晰但受感受野限制 | **偏模糊**（L2 取平均） | **清晰、最好** | 清晰、多样性好 |
| 训练稳定性 | 稳（就是交叉熵） | 稳 | **不稳、无 loss 曲线** | 稳 |
| latent 结构 | 无 | ✅ 连续、可插值、解缠 | ✅ 平滑可插值 | （LDM 借 VAE latent） |
| 可控性 | 弱（需另训 class-conditional） | $p(x\mid y)$：编码解码都加条件 | $G(z,y)$、$D(x,y)$ | **CFG / cross-attn，最强可控** |
| 讲义点名的死穴 | "Too slow on raw pixels" | "重建与先验两项互相拉扯" | "无 loss 曲线、不稳、难 scale" | "采样慢" |

**一句话记这表**：**质量看 GAN/扩散，似然看 AR，稳与 latent 看 VAE，速度看 GAN/VAE，慢是 AR 与扩散共同的原罪。** L14 的现代做法是「全都要」：VAE 提供 latent、GAN 当 LDM decoder 的对抗损失、AR 回到离散 latent、扩散当主引擎。

---

## 13. 常见坑 / 易错点

1. **以为课表 = 录像**：课表把 GAN 列在 L13，但 P13 录像几乎没讲 GAN（字幕 2 次），GAN 在 P14 与 `lecture_14.pdf` 前 35 页。找 GAN 的幻灯片别翻错文件。
2. **把 ELBO 当成「等于 $\log p(x)$」**：它是**下界**，差距恰好是 $D_{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))\ge0$。$q$ 越贴近真后验，下界越紧。
3. **漏掉 KL 散度的 $\ge0$ 方向**：是「丢掉一个非负项得到下界」，不是「丢掉负项」。写反了整个推导就错。
4. **以为 KL 需要采样**：对角高斯 + 标准正态先验有**闭式解**，不需要蒙特卡洛；只有重建项的期望需要采样（所以才要重参数化）。
5. **重参数化写成 $z=\mu+\sigma\cdot\varepsilon$ 却忘了 $\varepsilon$ 不参与求导**：$\varepsilon\sim N(0,I)$ 被当外部常数，梯度只经 $\mu,\sigma$ 回传；写成 `z = torch.normal(mu, sigma)` 会断图。
6. **把 posterior collapse 与 mode collapse 搞混**：前者是 VAE 的 KL→0、decoder 忽略 $z$；后者是 GAN 的 $G$ 只产少数模式。
7. **以为 GAN 有可监控的 loss**：$V$ 依赖 $G/D$ 相对强弱，不是样本质量的单调指标；评估要用 FID / IS，别盯训练曲线。
8. **认为 $D^*=1/2$ 是「$D$ 坏了」**：恰恰相反，这是 $p_G=p_{data}$ 达到最优的标志；此时 $C(G)=-\log4\approx-1.386$。
9. **把 256 路 softmax 换成 L2 回归**：会丢掉像素强度的多峰性，边缘变糊；讲义专门强调分类而非回归。
10. **以为 PixelCNN 训练也慢**：掩码卷积让**训练全图并行**，慢的是**采样**（逐像素串行）。这两件事常被一句「PixelCNN 慢」糊过去。
11. **以为贝叶斯公式能直接拼出条件生成模型**：理论上 $p(x\mid y)=p(y\mid x)p(x)/p(y)$ 成立，工程上两个模型的近似误差相乘，条件生成一律端到端直接训。
12. **把 WGAN / FID / IS 当成讲义内容**：这些是补充内容，2025 录像与两版讲义均未展开，考试按经典材料掌握即可，别在录像里找。
13. **把 teacher forcing 当成「模型自己能补全」**：训练时全图并行靠的是拿真值当前缀，采样时只能靠自己采出来的值当前缀。两者虽有分布差异（exposure bias），但**条件分布本身是同一个** —— 别因此误以为训练和采样在算两个不同的东西。
14. **GAN 的 D 步忘记 `detach()`**：梯度会串进 G，D 步顺手把 G 也改了，博弈结构被破坏 —— 这正是 §10.3「非平稳、loss 震荡」的技术根源之一。
15. **拿 VAE 的 bpd 和 AR 的 bpd 直接比大小**：ELBO 是下界，天然偏大；中间的 ELBO gap 就是 §7 里那个 $\ge 0$ 的第三项。

---

## 14. 自测题（17 道，每题附完整答案）

**Q1｜写出链式法则与 MLE 的关系，并算 $32\times32$ RGB 图的序列长度与单步最大交叉熵。**
> $p(x)=\prod_{i=1}^{T}p(x_i\mid x_{<i})$，取对数 $\log p(x)=\sum_i \log p(x_i\mid x_{<i})$，MLE 即最大化这个和、等价于逐位置交叉熵之和。$T=32\cdot32\cdot3=3072$；8-bit 离散值 → 256 类，单步最大 $-\log(1/256)=\ln256=8\ln2\approx5.545$ nats；整图 NLL 上界 $3072\times5.545\approx1.70\times10^4$ nats。

**Q2｜为什么 PixelCNN 要 Mask A + Mask B 两种掩码？只用一种会怎样？**
> Mask A 用在首层，屏蔽当前像素自身，防止抄答案；Mask B 用在后续层，允许「当前像素里已生成的通道」信息继续传递（RGB 的 R→G→B 因果）。若全用 A，每卷一层都继续屏蔽当前位置，堆几层后中心像素与输入完全无关；若首层就用 B，中心像素能看到自己，破坏因果约束，训练时等于泄漏答案、采样时分布不匹配。

**Q3｜量化说明「自回归在原始像素上太慢」。**
> $1024\times1024$ RGB 有 $T=1024^2\times3=3\,145\,728$ 个 subpixel，采样必须串行 $T$ 次前向。按 1 ms/次估算约 $3.15\times10^3$ s ≈ 52 分钟一张；即便 $256^2$ 也要约 20 万次。现代做法先把图压成离散 token（VQ-VAE 等），序列长度缩短 100–1000 倍。

**Q4｜写出 ELBO 完整三项分解，并说明为什么丢掉第三项得到的是下界而不是上界。**
> $\log p_\theta(x)=\mathbb{E}_{q}[\log p_\theta(x\mid z)]-D_{KL}(q_\phi(z\mid x)\|p(z))+D_{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))$。第三项是 KL 散度，恒 $\ge0$；从等式右边**减去一个非负数**只会变小，故剩余两项 $\le \log p(x)$，是下界。当 $q_\phi=p_\theta(z\mid x)$ 时该项为 0，下界取等。

**Q5｜推导 $D_{KL}(\mathcal{N}(\mu,\mathrm{diag}\sigma^2)\|\mathcal{N}(0,I))$ 的闭式解，并说明 $\mu=0,\sigma^2=1$ 时为何为 0。**
> 按定义 $\mathbb{E}_q[\log q-\log p]=\tfrac12\sum_j\big(\mu_j^2+\sigma_j^2-1-\ln\sigma_j^2\big)$。代入 $\mu_j=0,\sigma_j^2=1$：每项 $\tfrac12(0+1-1-\ln1)=0$，故总和 0 —— 两个分布完全相同，$q=p$ 时 KL 必为 0，与定义自洽。

**Q6｜手算：$J=2$，$\mu=(0,1)$，$\sigma^2=(1,0.5)$ 的 KL。若把第 2 维的 $\mu$ 改成 2，KL 变多少？**
> 原式：$j=1$ 得 0；$j=2$ 得 $\tfrac12(1+0.5-1-\ln0.5)=\tfrac12(0.5+0.6931)=0.5966$ → 合计 **0.597 nats**。改 $\mu_2=2$：$j=2$ 变 $\tfrac12(4+0.5-1+0.6931)=\tfrac12(4.1931)=2.0966$ → 合计 **2.097 nats**。$\mu$ 偏离 0 被平方级惩罚（$1\to2$ 使该项从 0.5 涨到 4）。

**Q7｜为什么采样 $z\sim q_\phi$ 会断梯度？重参数化如何修？给出维度校验。**
> `z ~ N(μ, σ²)` 是随机节点，对 $\mu,\sigma$ 无导数，反传到 sampling 就停。改写 $z=\mu+\sigma\odot\varepsilon,\ \varepsilon\sim N(0,I)$：随机性全在 $\varepsilon$（与参数无关，反向传播当常数），$z$ 对 $\mu,\sigma$ 是普通可导算术（$\partial z/\partial\mu=1,\ \partial z/\partial\sigma=\varepsilon$），梯度畅通。维度：$\mu,\sigma,\varepsilon,z\in\mathbb{R}^{J}$（如 $J=20$），$\odot$ 逐元素，$x\in\mathbb{R}^{784}\to z\in\mathbb{R}^{20}\to\hat x\in\mathbb{R}^{784}$。

**Q8｜重建项与先验项各自想要什么极端？训出来的模型为什么偏模糊？**
> 重建想要 $\sigma\to0$、每个 $x$ 有唯一 $\mu$（确定还原）；先验想要 $\sigma^2=I,\mu=0$。妥协结果是 $\sigma$ 不能太小，decoder 面对带噪声的 $z$ 只能输出「条件均值」，多个 plausible 重建被平均 → 模糊。判别式/对抗损失（L12 补洞用到、L14 LDM decoder 也用）能缓解这一点。

**Q9｜什么是 posterior collapse？给出两个可观测判据与两种补救。**
> $q_\phi(z\mid x)\to N(0,I)$，逐维 KL≈0、$\sigma\approx1$，decoder 完全忽略 $z$（强自回归 decoder 下尤甚）。判据：① 平均 KL 长期贴近 0；② 潜变量与重建质量无关（改 $z$ 输出不变）。补救：$\beta$-VAE（KL 加权）、KL annealing（KL 权重从 0 退火到 1）。属补充内容。

**Q10｜求最优判别器 $D^*$，并证明 $p_G=p_{data}$ 时 $C(G)=-\log4$。**
> 对固定 $G$，$V$  integrand 是 $p_{data}(x)\log y + p_G(x)\log(1-y)$，令导数为 0：$\frac{p_{data}}{y}-\frac{p_G}{1-y}=0\Rightarrow y=\frac{p_{data}}{p_{data}+p_G}$，即 $D^*$。代回：$C(G)=\mathbb{E}_{p_{data}}[\log\frac{p_{data}}{p_{data}+p_G}]+\mathbb{E}_{p_G}[\log\frac{p_G}{p_{data}+p_G}]=-\log4+2D_{JS}$。$p_G=p_{data}$ 时 $D_{JS}=0$，$C(G)=-\log4=-2\log2\approx-1.3863$，且 $D^*=1/2$。

**Q11｜训练初期 $G$ 为何学不动？写出修法并说明两者最优解相同。**
> 初期 $G$ 差、$D$ 轻易分辨，$D(G(z))\approx0$，$\nabla_G\log(1-D(G(z)))=\frac{-\nabla_G D(G(z))}{1-D(G(z))}$ 分子随之趋 0 → 梯度消失。改成 $\min_G -\log D(G(z))$，其梯度 $-\frac{\nabla_G D(G(z))}{D(G(z))}$ 在 $D$ 小时很大。两者都在 $p_G=p_{data}$ 处达到同一全局最优（只改变了优化路径的梯度尺度），故称 non-saturating。

**Q12｜为什么 GAN 的 $V$ 不能当 loss 曲线看？评估该用什么？**
> $V$ 是 $G$、$D$ 联合博弈的值，同样大小可由「$G$ 弱 $D$ 强」或「$G$ 强 $D$ 弱」等多种组合产生，不是样本质量的单变量单调指标。评估用 **FID**（Inception 特征的两个高斯间 Fréchet 距离，越小越好）与 **IS**（$\exp\mathbb{E}_x\mathrm{KL}(p(y\mid x)\|p(y))$，越大越好）；IS 不惩罚「背下训练集」，需配合 FID。均为补充内容。

**Q13｜把四类模型按「样本质量 / 似然 / 训练稳定性 / 采样速度」排个序，并说明 L14 如何取长补短。**
> 质量：GAN ≈ 扩散 > AR > VAE（糊）；似然：AR 精确 > VAE 下界 > GAN/扩散不可算；稳定性：AR ≈ VAE ≈ 扩散 > GAN；速度：GAN ≈ VAE（一次前向）> 扩散（约 1000 步，DDIM 50 步）> AR（逐像素）。L14 的 Latent Diffusion 用 VAE 压 latent 省算力、用 GAN 的对抗损失修 decoder 清晰度、AR 回到离散 latent 做似然、扩散当主引擎 —— 四者没有被消灭，而是变成零件（讲义 L14 结尾明确回收）。

**Q14｜条件生成模型里，GAN 的判别器为什么也必须看到条件 $y$？只给生成器看会怎样？**
> 若 $D$ 看不到 $y$，它只能判断「像不像真图」，无法判断「符不符合这个条件」；而 $G$ 看到 $y$，生成出来的图对不对条件全靠 $D$ 给的信号 —— 两者目标不一致，$G$ 会学会**忽略** $y$（条件不生效）。正确做法是 $D(x,y)$ 与 $G(z,y)$ 都吃条件，让判别器去学「这张 $x$ 和这个 $y$ 匹不匹配」。对比：AR 把 $y$ 加进每个条件分布 $p(x_i\mid x_{<i},y)$；VAE 在 encoder 与 decoder 两端都加；扩散用 cross-attention 注入（L14）。

**Q15｜PixelCNN 训练时为什么能一次前向算完所有位置的损失？采样时为什么不能？**
> 因为因果掩码保证第 $i$ 个位置只看得到 $<i$ 的像素，训练时把整张真图喂进去，第 $i$ 个位置的预测天然就是「已知真前缀」下的条件分布 —— 与采样时的条件分布是同一个，区别只在**前缀取自真值还是自己采的**（teacher forcing）。采样时没有真值可用，第 $i$ 步的输入依赖第 $i-1$ 步的采样结果，无法并行，必须串行 $T$ 次。

**Q16｜写出 GAN 一个 batch 的训练循环，并说明 D 步为什么要 `detach()`。**
> 见 §9.3 的伪代码：D 步取真图 + `G(z).detach()` 出的假图，算 `BCE(D(x_real),1)+BCE(D(x_fake),0)`，只更新 D；G 步重新采 $z$，算 `BCE(D(G(z)),1)`（非饱和形式），只更新 G。`detach()` 是为了让 D 的损失**不回传到 G**：否则 D 步会顺手把 G 也改了，「固定 D 求 $D^*$」的博弈假设被破坏，训练变成两个目标互相拉扯的联合优化 —— 这正是 §10.3「非平稳、振荡」的根源。

**Q17｜bpd 是什么？为什么 AR / VAE 能报而 GAN 不能？VAE 的 bpd 为什么天然吃亏？**
> bpd（bits per dimension）$=\text{NLL(nats)}/(D\ln2)$，$D=H\times W\times C$。作用是把几千上万 nats 的 NLL 折算成「每维多少 bit」的可比量。$32\times32$ RGB 上均匀分布（每维 $\ln256$）给出 **8.00 bpd**，这是理论上界；PixelCNN++ 在 CIFAR-10 上约 **2.92 bpd**。AR 能报是因为它算的是精确 $\log p(x)$；VAE 能报但报的是 **ELBO 下界**，天然大于真实 NLL，中间隔着 §7 的第三项 $D_{KL}(q_\phi\|p_\theta)\ge0$，因此两者 bpd 不能直接比大小；GAN 根本没法似然（没有 $p(x)$ 这个数），只能用 FID / IS。

---

## 15. 与前后讲衔接

| 关联 | 具体指向 | 说明 |
|---|---|---|
| **L12 自监督 → 本讲** | L12 的补洞 / inpainting 任务用了**对抗损失** | 但 GAN 的 minmax 目标、$D^*$、JS 散度到本讲（严格说 P14 录像）才讲清；L12 只是「先拿来用」 |
| **L9 → L14 / A3** | L9 的 **U-Net**（语义分割的跳接 encoder-decoder） | 在 **A3 的 DDPM 起始代码 `unet.py` 里被复用**为去噪网络，加 timestep embedding 与 self-attention；L13 本身不用 U-Net |
| **本讲 → L14** | 分类树最后一格「隐式·间接：扩散」 | L13 结尾预告；L14 把 VAE/GAN/AR 全部收编为现代文生图管线的部件 |
| **本讲 → L16** | L16 的文生图 / 视觉语言模型 | 需要 **L14 的扩散模型 + cross-attention 条件注入**；本讲的 $p(x\mid y)$ 是它的概率原型 |
| **L7 / L8 → 本讲** | RNN / Transformer 的「预测下一个」 | 自回归 $p(x_i\mid x_{<i})$ 就是第 7 讲语言建模换到像素上；掩码卷积 ≈ causal attention mask |
| **L4 → 本讲** | 反向传播 / 计算图 | 重参数化的全部意义就是让梯度能穿过采样节点流回 encoder |
| **A3（05/15 放出）** | Q3 是 **DDPM**，不是 VAE/GAN | L13 三类模型只考概念，动手实现落在 L14 / A3 |

---

## 16. 官方资源与论文链接

| 类别 | 链接 |
|---|---|
| 官方 2025 课表 | https://cs231n.stanford.edu/2025/schedule.html |
| 官方 2026 课表 | https://cs231n.stanford.edu/schedule.html |
| L13 讲义（2026 / 2025） | https://cs231n.stanford.edu/slides/2026/lecture_13.pdf ／ https://cs231n.stanford.edu/slides/2025/lecture_13.pdf |
| L14 讲义（GAN slides 8–35 在此文件） | https://cs231n.stanford.edu/slides/2026/lecture_14.pdf |
| 课表指定阅读 | https://yunfanj.com/blog/2021/01/11/ELBO.html |
| 逐讲解读（版本差异主要来源） | http://quidproquo.cc/posts/ai/2026-09-30-cs231n-generative-models-vae-gan ／ https://tuananhbui89.github.io/blog/2025/cs231n-2025-lec13 |
| VAE | Kingma & Welling, *Auto-Encoding Variational Bayes*, 2013 — https://arxiv.org/abs/1312.6114 |
| GAN | Goodfellow et al., *Generative Adversarial Nets*, 2014 — https://arxiv.org/abs/1406.2661 |
| PixelRNN / PixelCNN | van den Oord et al., 2016 — https://arxiv.org/abs/1601.06759 ／ https://arxiv.org/abs/1606.05328 |
| DCGAN | Radford et al., ICLR 2016 — https://arxiv.org/abs/1511.06434 |
| StyleGAN | Karras et al., 2019 — https://arxiv.org/abs/1812.04948 |
| WGAN / FID（补充） | https://arxiv.org/abs/1701.07875 ／ https://arxiv.org/abs/1706.08500 |
| 2025 公开录像 | Stanford Online YouTube 播放列表（Spring 2025 Lecture 13 / 14） |

---

## 17. 准确性边界与版本差异

### 17.1 必写声明

> **该分 P 无公开字幕，属依官方材料的知识点体系梳理，非逐字稿。** B 站 P13 没有可逐句对照的公开中文字幕；本文的「录像讲了什么」来自 quidproquo 对 Stanford Online **YouTube 官方 2025 录像英文字幕**的核对（标注日期 2026-10-10）、以及 summarizeyoutubevideo 等第三方字幕摘要，再与两版讲义、课表交叉印证。它不是逐字转写，也不保证与 B 站画面的每一秒一一对应。

### 17.2 三方版本差异清单（本讲最重要）

| 内容 | 课表（2025 / 2026 大纲） | 2025 录像 P13（1:12:31） | 讲义 `lecture_13.pdf` / `lecture_14.pdf` |
|---|---|---|---|
| 判别式/生成式、分类树、density | 列在 L13 | ✅ 字幕有 | ✅ 约 slides 35–47 |
| 自回归 + PixelCNN | 列在 L13（Autoregressive Models） | ✅ 字幕有 chain rule、MLE | ✅ 约 slides 55–60 |
| VAE + ELBO + 重参数化 | 列在 L13（VAE） | ✅ 字幕有 | ✅ slides 75–112（ELBO 92–103） |
| **GAN（minmax / D\* / JS / DCGAN / StyleGAN）** | **列在 L13** | **❌ 字幕 GAN 仅 2 次，实际在 P14（L14 录像）** | **❌ 不在 `lecture_13.pdf`；在 `lecture_14.pdf` slides 8–35** |
| WGAN / FID / IS / Gated PixelCNN / PixelCNN++ | ❌ 未列 | ❌ 未出现 | ❌ 未出现 → **纯「补充内容」** |
| posterior collapse 名词与补救 | ❌ | ❌ | 只讲「两项拔河」，名词/补救为补充 |
| 条件生成 $p(x\mid y)$ 的三类落地 | 列在 L13（Generative Models 主题下） | ✅ 字幕有 conditional generation | ✅ §3.1 为讲义体系化整理 |
| bpd（bits per dimension）指标 | ❌ | ❌ | ❌ 未出现 → **补充内容**（§10.4） |

另一个年份差异：用户给定的 **2025 课表日期为 05/15（L13）、05/20（L14）、05/22（L15）**；而 WebFetch 实取的 **2026 官方课表为 05/14（L13）、05/19（L14）、05/21（L15）**，2026 版还在 05/12 安排了随堂期中、05/15 是 Milestone 1。**日期按用户给定的 2025 口径填写**，此处仅注明两年不同。

### 17.3 数字来源分层（不把话说满）

| 层级 | 例子 | 可信度 |
|---|---|---|
| **A. 官方直接核实** | 课表三个子题名、讲义链接格式、建议阅读 ELBO 博客、A3 于 05/15 放出 | WebFetch 实取 2026 官方 schedule + 用户给定 2025 元信息 |
| **B. 逐讲解读 + 字幕核对** | 录像时长 1:12:30 / 1:12:08、讲义 slides 编号 92–103 / 8–35、"GAN 字幕仅 2 次"、2026 版 lecture_14.pdf 共 122 页 | quidproquo 标注 2026-10-10 核对，非本人逐页下载 PDF 验证，**引用时保留「据解读」口径** |
| **C. 经典论文 / 教材 / 开源实现** | $\ln256\approx5.545$、$T=3072$、KL 闭式解、$-2\log2\approx-1.386$、FID/IS 公式、256 路 softmax、2016–2021 年份 | 数学可自行复核；标「约」或「典型值」 |
| **D. 第三方摘要 / 补充** | ShapeNet 类数字、2025 录像内容清单、WGAN/FID 属补充 | 仅作体系完整，不作为讲义原文引用 |
| **E. 本轮补充（可自算复核）** | §10.4 的 bpd 换算（均匀上界 8.00、PixelCNN++ 2.92 → 6218 nats）、§3.1/§5.3.1/§9.3 的伪代码与维度校验 | 数学已本地重算复核；**伪代码为教学写法，非讲义逐字内容** |

**未做 / 做不到的事**：未逐页下载 `lecture_13.pdf` / `lecture_14.pdf` PDF 校验页数（下载超时即放弃，按用户指示改用解读文章）；未编造任何讲义页码或论文实验数字；不确定的数值一律加「约」或标注来源层级。**课表列了但讲义/录像没讲的内容（GAN 细部、WGAN/FID 等）已按经典材料补全并明确标注为「补充内容」。**
