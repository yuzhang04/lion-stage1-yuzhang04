# CS231n 第 14 讲｜生成模型（二）：扩散模型（完整 · 直白）

> 配套视频：B 站 `BV1YJ3PzLEiW` P14「14.Lecture 14 生成模型（二）」
> 整理口径：**完整**（覆盖课表全部子题 + 讲义细节 + A3 作业 + 常考补充）、**直白**（先说人话，再给公式与数字）

---

## 0. 元信息与核实结果

| 项目 | 内容 |
|---|---|
| B 站分 P | P14「14.Lecture 14 生成模型（二）」 |
| 时长 | **4329 s = 1:12:09** |
| 官方对应 | Stanford CS231n Spring 2025 Lecture 14「Generative Models 2」（05/20） |
| 讲者 | **Justin Johnson** |
| 时长比对 | Stanford Online 公开录像标注 **1:12:08**，与 P14 的 1:12:09 **逐秒吻合**（quidproquo 依字幕核对，2026-10-10） |
| 官方讲义 | [2026 版 lecture_14.pdf](https://cs231n.stanford.edu/slides/2026/lecture_14.pdf)（**122 页**，据 quidproquo 逐页解读）／[2025 版 lecture_14.pdf](https://cs231n.stanford.edu/slides/2025/lecture_14.pdf)。**前 35 页是 GAN，diffusion 从第 36 页开始** |
| 课表大纲 | ① **Diffusion models**（2026 课表同样只列这一个主题） |
| 建议阅读 | 课表本讲未列；讲义 slide 118 推荐 Sander Dieleman《Perspectives on Diffusion》；slide 36 列五篇奠基论文 |
| 作业 | **A3 Q3 实现 DDPM**：`DDPM.ipynb` + 起始代码 `unet.py`、`gaussian_diffusion.py`（A3 于 L13 的 05/15 放出） |

### ⚠️ 本讲最大的一个落差（务必先读，否则会「按错教材」）

**用户熟悉的经典 DDPM 数学（Ho 2020：$q(x_t|x_{t-1})$、$\varepsilon$-预测、$L_{simple}$、$T=1000$），并不是 2025 录像 L14 的主讲内容。**

- **2025 录像 P14 字幕**（quidproquo 2026-10-10 核对）：讲的是 **GAN 回顾 + discriminator + StyleGAN**，然后 **rectified flow / flow matching**、classifier-free guidance、latent diffusion、DiT、video diffusion（Sora / Veo）。原文明确写：**「DDPM、DC-GAN 等名字没有出现在字幕里」**。
- **2026 讲义 `lecture_14.pdf`（122 页）**：slide 36 列五篇奠基论文，slide 37 直接警告「**这个领域的术语和符号一团乱**」，于是课程**只教一个干净的现代版本 —— rectified flow**：训练时在「数据 ↔ 噪声」的连线上取一点，让网络预测从数据指向噪声的速度；生成时从噪声反向走**约 50 步**。直到 slides 110–120 才把 VP / VE、$\varepsilon$/$v$/x-预测收进「广义 diffusion」框架，并交代 latent variable / score function / SDE 三种数学观点。
- **经典 DDPM 公式在哪**：在 **A3 的 `gaussian_diffusion.py` 起始代码**（注释写着 `x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·noise`，默认 `pred_noise`）、**Ho et al. 2020 论文**、以及讲义「广义框架」的 VP 特例里。quidproquo 明确提醒：**「A3 要你实现的是 DDPM，不是课堂上当主角的 rectified flow」**，两讲之间靠广义框架对齐记号。

> 因此本笔记的处理：**第 3–9 节、第 11–15 节 = 用户要求的经典 DDPM / 现代扩散知识体系**，按 A3 与 Ho 2020 补全，逐节标注「属作业 / 经典材料，2025 录像未从这套数学讲起」；**第 10 节 = 2026 讲义 + 2025 录像实际主讲的 rectified flow**；**第 7 节三种数学观点 / 第 9 节文生图 = 录像确实讲到、但按通用教材系统化**。**所有课表/录像/讲义都没讲的细节一律标「补充内容」。**

---

## 1. 一句话讲完

第 13 讲的三类模型要么「一次画完」（GAN、VAE），要么「一个像素一个像素画」（AR）。扩散模型选了第四条路：**先把一张真图慢慢加噪声毁成纯噪声，再训练一个网络学会「倒着把噪声一点点擦掉」；生成时就从一团纯噪声出发，反复擦 T 次，擦出一张新图**。

结构上的一句话：**用「稳定的去噪 MSE 训练」换「昂贵的迭代采样」**——训练比 GAN 稳、样本比 VAE 清晰、覆盖比 AR 快，代价是采样要跑几十到上千次网络。L16 的文生图就是在它上面挂了个文字条件。

---

## 2. 全讲地图

```
【lecture_14.pdf 前 35 页】GAN 回顾（承接 L13 课表子题，见 L13 第 9–10 节）
        ↓
slide 36：五篇奠基论文（Sohl-Dickstein'15 / Song&Ermon'19 /
          Ho'20 DDPM / Song'21 SDE / Song'21 DDIM）
slide 37：警告「术语符号一团乱」→ 只教一个干净版本 rectified flow
        ↓
┌─ A. 直觉（slide 41）─────────────────────────────────┐
│  选噪声分布 → 按 t 加噪 → 训 f_θ(x_t,t) 去一点噪      │
│  生成：x₁(纯噪声) ──重复 T 次──> x₀(清晰图)           │
│  分类树定位：隐式密度 · 间接采样（indirect implicit）  │
└──────────────────────────────────────────────────────┘
        ↓
┌─ B. 经典 DDPM 数学（A3 / Ho 2020，本笔记第 3–7 节）──┐
│  前向 q(x_t|x_{t-1})=N(√(1−β_t)x_{t-1}, β_t I)       │
│  一步到位 x_t=√ᾱ_t x₀+√(1−ᾱ_t)ε                      │
│  反向 p_θ(x_{t-1}|x_t)，ε-预测，L_simple=‖ε−ε_θ‖²   │
│  训练 1 次前向/batch vs 采样 T 次/图 → §5.1           │
│  调度 linear/cosine，T≈1000 → DDIM 50–100 步加速      │
└──────────────────────────────────────────────────────┘
        ↓
┌─ C. 现代实用零件（录像主讲）─────────────────────────┐
│  CFG：ε̂=ε_uncond+w(ε_cond−ε_uncond)，w≈7.5          │
│  Latent Diffusion：在 VAE latent 做扩散，f=8 省算力  │
│  文生图：CLIP text encoder + cross-attention         │
│  DiT 去噪器 / 蒸馏减步数 / 视频扩散                  │
└──────────────────────────────────────────────────────┘
        ↓
slides 110–120：广义框架（VP/VE、ε/v/x 预测）+ 三种观点
              + 自回归在离散 latent 上回归（VQ-VAE）
        ↓
评估：FID（必报步数）/ bpd（变分下界）→ §10.5
        ↓
暗线：VAE 提供 latent、GAN 修 decoder、AR 回离散 token、
      扩散当引擎 —— 四种范式谁也没被消灭，都成了零件。
```

---

## 3. 扩散的直觉与分类树定位

**直白解释**：把一滴墨滴进水里，它会慢慢散开直到整杯均匀；把这个过程**倒着放**，均匀的颜色又聚回一滴墨。扩散模型就是学这个「倒放」：前向加噪是**物理上已知、无需学习**的，反向去噪才是要训的网络。

**讲义 slide 41 的三句话**（据 quidproquo 逐页解读）：
1. 选一个噪声分布，通常单位高斯 $\mathcal{N}(0,I)$；
2. 用不同噪声强度 $t$ 破坏数据 $x$ 得到 $x_t$，$t=0$ 无噪声、$t=1$ 全噪声；
3. 训一个网络 $f_\theta(x_t,t)$，唯一任务是**去掉一点点噪声**；生成时从 $x_1$ 出发反复调用 $f_\theta$ 直到 $x_0$。

| 定位 | 值 |
|---|---|
| 分类树位置 | 隐式密度 · **间接采样**（iterative procedure to approximate samples） |
| 能否算 $p(x)$ | 不能显式写出（但有 ELBO / score / SDE 三种解释） |
| 采样 | 从噪声迭代去噪，T 次网络前向 |
| 训练 | 一个 MSE， Stable，无对抗博弈 |

**具体数字**：DDPM 原始设定 $T=1000$；2026 讲义的 rectified flow 用**约 50 步**；DDIM / DPM-Solver 可压到 50–100 / 10–20 步。**每生成一张图 = T 次完整网络前向**，这是扩散相对 GAN「一次前向」的核心代价（见第 13 节）。

---

## 4. 前向加噪：从单步到一步到位（A3 / Ho 2020）

> **来源标注**：本节公式是 **A3 `gaussian_diffusion.py` 与 Ho et al. 2020 DDPM** 的经典形式，属广义框架的 VP 特例；**2025 录像 P14 未从这套数学讲起**（字幕无 DDPM），改用第 10 节的 rectified flow。

### 4.1 单步马尔可夫加噪

**直白解释**：每一步只往图里掺一点点高斯噪声，掺的比例由 $\beta_t$ 控制；同时把原信号乘 $\sqrt{1-\beta_t}$ 缩一点，好让方差大致守恒（不至于越加越亮）。

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right),\qquad \beta_t\in(0,1)$$

$$x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_{t},\quad \varepsilon_t\sim\mathcal{N}(0,I)$$

**维度校验**：$x_t,\varepsilon_t\in\mathbb{R}^{C\times H\times W}$（如 $3\times32\times32$），$\beta_t$ 是标量，$\sqrt{\beta_t}\varepsilon_t$ 逐元素同形相加。

### 4.2 一步到位（重参数化反复代入）

记 $\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$。把两个独立高斯合并（$\sqrt{\alpha_t}\cdot\sqrt{\beta}\varepsilon_a + \sqrt{\beta_t}\varepsilon_b$ 仍是高斯，方差相加），可递推得**闭式**：

$$q(x_t\mid x_0)=\mathcal{N}\!\left(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\right)$$

$$\boxed{\ x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,I)\ }$$

**重要性**：训练时不需要真的迭代 $t$ 次加噪，**一次采样 $\varepsilon$ 就能造出任意时刻 $t$ 的 $x_t$**，这是 DDPM 训练高效的关键。$T$ 足够大时 $\bar\alpha_T\to0$，$x_T\approx\mathcal{N}(0,I)$。

**手算（linear 调度前两步）**：$\beta_1=10^{-4}$，$\beta_T=0.02$，$T=1000$，线性 $\beta_t=\beta_1+\frac{t-1}{T-1}(\beta_T-\beta_1)$，步长 $\frac{0.0199}{999}\approx1.992\times10^{-5}$。
- $t=1$：$\alpha_1=0.9999$，$\bar\alpha_1=0.9999$，$x_1\approx0.99995\,x_0+0.01000\,\varepsilon$
- $t=2$：$\beta_2\approx1.1992\times10^{-4}$，$\alpha_2\approx0.99988008$，$\bar\alpha_2\approx0.9999\times0.99988008\approx0.99978009$
- 故 $x_2\approx\sqrt{0.99978}\,x_0+\sqrt{0.00021991}\,\varepsilon\approx0.99989\,x_0+0.01483\,\varepsilon$

可见前两步噪声还极小（系数 0.015），到 $t=1000$ 时 $\beta_{1000}=0.02$、$\alpha_{1000}=0.98$、$\bar\alpha_{1000}\approx0$，$x_T$ 已是纯噪声。

---

## 5. 反向去噪与 $\varepsilon$-预测、$L_{simple}$（A3 / Ho 2020）

**直白解释**：反向过程 $p_\theta(x_{t-1}\mid x_t)$ 未知，用一个网络去估。Ho 2020 的关键简化是：**不直接预测均值，改预测「当初加进去的那团噪声 $\varepsilon$」**——因为由 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ 反解，知道 $\varepsilon$ 就等于知道 $x_0$ 和均值。

$$p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\!\left(\mu_\theta(x_t,t),\ \Sigma_\theta(x_t,t)\right)$$

$$\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\right),\qquad \tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t$$

**简化损失**（Ho 2020 发现比完整 VLB 加权更好）：

$$\boxed{\ L_{simple}=\mathbb{E}_{t,\,x_0,\,\varepsilon}\Big[\big\|\varepsilon-\varepsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\ t\big)\big\|_2^2\ \Big]\ }$$

**训练四步**：① 取一张真图 $x_0$；② 均匀采 $t\in\{1,\dots,T\}$；③ 采 $\varepsilon\sim\mathcal{N}(0,I)$；④ 用 4.2 式造 $x_t$，让网络预测 $\varepsilon$，算 MSE。**采样时**从 $x_T\sim\mathcal{N}(0,I)$ 起，按 $\mu_\theta$ 逐步回退并在 $t>0$ 时加 $\sqrt{\tilde\beta_t}\,z$ 的随机噪声，$t=0$ 不加噪直接返回均值。

**与 score matching 的联系**（讲义 slides 115–117 的一种观点，补充）：score 是 $\nabla_x\log p(x)$，指向高密度方向；噪声预测与 score 满足 $s_\theta(x_t,t)=-\varepsilon_\theta(x_t,t)/\sqrt{1-\bar\alpha_t}$，所以「预测噪声」等价于「学每个噪声级下的 score」。

**维度校验**：$\varepsilon_\theta$ 输入 $x_t\in\mathbb{R}^{C\times H\times W}$ + 标量 $t$（经 sinusoidal embedding 注入每个残差块），输出与 $x_t$ **同形**的噪声张量；$L_{simple}$ 是标量。 backbone 是 **U-Net**（见第 11 节）。

### 5.1 完整的训练与采样循环（A3 就是这两段）

**直白解释**：训练是「**给一张图、随机挑一个噪声级、让它猜噪声**」，一步一个 MSE；采样是「**从纯噪声出发，倒着走 1000 步，每步问网络一句『该往哪走』**」。

训练一步（伪代码）：

```
for x0 in dataloader:                      # x0: [B, 3, 32, 32]
    t   = randint(0, T, [B])               # 每个样本一个噪声级
    eps = randn_like(x0)                   # [B, 3, 32, 32]
    xt  = sqrt(abar[t])[:, None, None, None] * x0 \
         + sqrt(1 - abar[t])[:, None, None, None] * eps   # 一步到位造 x_t
    pred = model(xt, t)                    # U-Net，输出与 x_t 同形
    loss = ((pred - eps) ** 2).mean()       # L_simple
    loss.backward(); opt.step()
```

**注意 `abar[t]` 要能按 batch 内每个样本取不同值** —— 所以要 `gather` 成 `[B]` 再 `[:, None, None, None]` 广播到 4 维。这正是 A3 `gaussian_diffusion.py` 里 `extract()` 那个函数在做的事（**A3 实现要点**）。

采样一步（伪代码，DDPM ancestral）：

```
x = randn_like(x0)                         # x_T ~ N(0, I)
for t in reversed(range(T)):                # t = T-1 ... 0
    eps = model(x, t)                      # 预测噪声
    mean = (x - beta[t] / sqrt(1 - abar[t]) * eps) / sqrt(alpha[t])
    if t > 0:
        x = mean + sqrt(tilde_beta[t]) * randn_like(x)   # 采样是随机的
    else:
        x = mean                           # t=0 不再加噪
```

**三个必须记住的点**：

| 点 | 说明 |
|---|---|
| **训练不迭代 $t$ 次** | 一次采样 $\varepsilon$ 就造出任意 $t$ 的 $x_t$（§4.2 一步到位），这是训练可行的关键 |
| **采样才迭代 $T$ 次** | 每次都要跑一遍完整 U-Net —— 这就是扩散「采样慢」的物理来源 |
| **`t=0` 不加噪** | 最后一步直接输出均值；中间步都要加 $\sqrt{\tilde\beta_t}z$ 的随机性 |

**训练 vs 采样对照**：

| | 训练 | 采样 |
|---|---|---|
| 网络前向次数 | **每 batch 1 次** | **每张图 $T=1000$ 次** |
| 随机性来源 | 采 $t$、采 $\varepsilon$ | 每步加 $\sqrt{\tilde\beta_t}z$ |
| 能否并行 | 整个 batch 并行 | 步与步**串行**（$t$ 递减） |
| 是否有标签 | 有（$x_0$ 是真图） | 无（只有噪声） |

**手算（$T=3$ 的迷你版）**：设 $\bar\alpha=[1.0,\,0.9,\,0.6,\,0.2]$，$\beta=[0.1,\,0.3,\,0.8]$（示意值，非真实调度），$\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$：
- $t=2$：$\tilde\beta_2=0.8\cdot\frac{1-0.9}{1-0.6}=0.8\cdot0.25=0.2$
- $t=1$：$\tilde\beta_1=0.3\cdot\frac{1-1.0}{1-0.9}=0$
可见 $t=1$ 步 $\tilde\beta=0$（不注入随机性），只有 $t\ge2$ 才有随机注入 —— 与「$t=0$ 不加噪」的边界情况一致。

---

## 6. $\beta$ / $\bar\alpha$ 调度与 $T\approx1000$（A3 / 论文）

**直白解释**：$\beta_t$ 决定「每一步毁掉多少信息」。线性调度最简单，但在低分辨率图上**信息损失的时间分布不理想** —— 中段（$t\approx260\sim500$，即前 26%~50%）信号掉得最快，而**后段（$t>670$）信号已经不足 1%，大量算力花在「几乎纯噪声」的空转步上**；cosine 调度在两端变化慢、中间均匀，FID 更好。

**linear 调度的信号衰减实测**（$T=1000$，$\bar\alpha_t$ 递推）：

| $t$ | $\bar\alpha_t$ | 信号系数 $\sqrt{\bar\alpha_t}$ | 噪声系数 $\sqrt{1-\bar\alpha_t}$ | 状态 |
|---|---|---|---|---|
| 1 | 0.999900 | 0.9999 | 0.0100 | 几乎无损 |
| 100 | 0.897018 | 0.9471 | 0.3209 | 轻微加噪 |
| 200 | 0.659039 | **0.8118** | 0.5839 | 信号仍占 81% |
| 300 | 0.396420 | 0.6296 | 0.7769 | 噪声略多于信号 |
| 500 | 0.078587 | 0.2803 | 0.9599 | 接近纯噪声 |
| 700 | 0.006966 | 0.0835 | 0.9965 | 信号 < 9% |
| 1000 | 0.000040 | **0.0064** | 1.0000 | 纯噪声 |

**关键门槛**：$\bar\alpha_t<0.5$ 首次出现在 $t\approx260$（前 26%），$\bar\alpha_t<0.01$（信号不足 1%）首次出现在 $t\approx674$（**前 67%**）—— 也就是说 **后 33% 的步几乎在纯噪声上打转**，这正是 cosine 调度要修的地方。

> ⚠️ **常见误传**：说「linear 调度前 20% 步就几乎全是噪声」是**错的**。实测 $t=200$ 时信号系数仍有 0.8118，图像主体结构还在；真正的纯噪声要到 $t\approx674$ 之后。正确的说法是「**中段掉信息最快、后段大量空转**」。

| 调度 | 定义 | 出处 | 行为 |
|---|---|---|---|
| **Linear** | $\beta_t$ 从 $10^{-4}$ 线性升到 $0.02$，$T=1000$ | Ho et al. 2020 DDPM | 早期信息丢失快，近纯噪声步偏多 |
| **Cosine** | $\bar\alpha_t=\dfrac{f(t)}{f(0)}$，$f(t)=\cos^2\!\left(\dfrac{t/T+s}{1+s}\cdot\dfrac{\pi}{2}\right)$，$s=0.008$ | Nichol & Dhariwal 2021 (iDDPM) | 两端慢、中间均匀；$64^2$ 改善明显 |
| Sigmoid / Learned | S 形 / 端到端学 | 后续工作（补充内容） | 平滑中点 / 自适应 |

**手算（cosine，$t=0$ 与 $t=T$）**：$f(0)=\cos^2\!\big(\frac{s}{1+s}\cdot\frac{\pi}{2}\big)\approx\cos^2(0.0125)\approx0.99984$，故 $\bar\alpha_0\approx1$；$f(T)=\cos^2\!\big(\frac{1+s}{1+s}\cdot\frac{\pi}{2}\big)=\cos^2(\pi/2)=0$，故 $\bar\alpha_T=0$，正好 $x_T\sim\mathcal{N}(0,I)$。偏移 $s=0.008$ 的作用是防止 $t=0$ 附近 $\beta_t$ 太小。

**数字分层**：$T=1000$、$10^{-4}\!\to\!0.02$ 来自 **Ho 2020 / A3 起始代码**（C 层，可自行复核）；cosine 的 $s=0.008$ 来自 **iDDPM 论文**（C 层）；「2026 讲义偏好偏重中间噪声的 logit-normal / shifted 调度」来自 **quidproquo 与录像摘要**（B 层）。

---

## 7. DDIM 加速采样与三种数学观点

### 7.1 为什么能加速

**直白解释**：DDPM 的采样是**随机**的（每步都加新噪声），同一噪声种子每次走出不同轨迹。DDIM 构造一个**非马尔可夫、确定性**的反向过程，训练目标不变（仍用同一个 $\varepsilon_\theta$），但采样可以「跳步」——只在一个 $t$ 的子序列上求值，同种子结果可复现，还支持 latent 插值。

| 采样器 | 步数 | 性质 |
|---|---|---|
| DDPM ancestral | ≈1000 | 随机，最慢 |
| **DDIM** | **50–100** | **确定性**，同种子可复现、可插值 |
| DPM-Solver / DPM-Solver++ | 10–20 | ODE 高阶求解器（补充） |
| Consistency / 对抗扩散蒸馏 | 4–8 甚至 1 | 蒸馏（补充） |
| Rectified flow（2026 讲义） | ≈50 | 直线路径，见第 10 节 |

**手算**：1000 步 → 50 步 = **20× 加速**；若单步前向 20 ms，则从约 20 s 降到约 1 s/图（数量级估算，非讲义数字）。

### 7.2 DDIM 的确定性更新公式（补充内容，公式可自算复核）

**直白解释**：DDPM 每步都加新噪声，所以走的是随机轨迹；DDIM 把「加多少噪声」交给**你选的一串时间点**决定，于是同样的起点必然走到同样的终点 —— 确定性。

**DDPM 的后验**（真正随机的那一步）：

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\Big) + \sigma_t z,\qquad \sigma_t^2=\tilde\beta_t$$

**DDIM 的确定性更新**（把系数换成由 $\sigma_t$ 反解出来的 $\alpha_t$）：

$$x_{t-1}=\sqrt{\bar\alpha_{t-1}}\Big(\underbrace{\frac{x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}}_{=\ \hat x_0\ \text{的估计}}\Big)+\sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_\theta(x_t,t)$$

**三个要点**：

| 要点 | 说明 |
|---|---|
| **同一个 $\varepsilon_\theta$** | 训练目标一字未改，所以**不需要重训** |
| **跳过中间步** | 在 $t$ 的一个子序列 $\tau_1>\tau_2>\cdots>\tau_S$（如 1000 选 50）上求值，步数直接降到 $S$ |
| **可复现 / 可插值** | 同种子 + 同子序列 → 同结果；latent 之间线性插值，解码图平滑过渡 |

**手算直觉**：DDPM 的 $x_{t-1}$ 里有一项 $\sigma_t z$，$z$ 是新采的随机数 —— 这就是不可复现的来源。DDIM 把这一项换成由 $\varepsilon_\theta$ 决定的确定性表达式，$z$ 被彻底移除。注意两式在 $\sigma_t=\tilde\beta_t^{1/2}$ 时**数值等价** —— DDIM 并没有改变模型，只是换了一条采样路径。

### 7.3 三种等价的数学观点（讲义 slides 115–117）

| 观点 | 说法 | 代表论文 |
|---|---|---|
| **Latent variable model** | 加噪过程已知，训网络近似反向过程，优化**变分下界**（和 VAE 同一套 ELBO） | Sohl-Dickstein 2015、DDPM |
| **Score function** | 学 $\nabla_x\log p(x)$（指向高密度的向量场），再用 Langevin / 逐步采样 | Song & Ermon 2019 |
| **SDE** | 前向写成连续时间 SDE $dx=f(x,t)dt+g(t)dw$，反向解 reverse-time SDE | Song et al. 2021 |

讲义 slide 118 推荐 Sander Dieleman《Perspectives on Diffusion》。**这三种观点正是把第 4–6 节的 DDPM 与第 10 节的 rectified flow 接起来的桥**（广义框架 slides 110–115：$x_t=a(t)x_0+b(t)\varepsilon$，预测目标可选 x / $\varepsilon$ / $v$）。

---

## 8. Classifier Guidance → Classifier-Free Guidance（录像主讲）

**直白解释**：想按条件（类别 / 文字）生成，就得让去噪过程「往条件方向偏一点」。最早是外挂一个分类器，用它的梯度去推；后来发现**不需要额外分类器**：训练时随机把条件丢掉，让同一个网络同时学会「有条件」和「无条件」两个预测，推理时把两者的差放大即可。

$$\boxed{\ \hat\varepsilon = \varepsilon_{uncond} + w\,\big(\varepsilon_{cond}-\varepsilon_{uncond}\big)\ =\ \varepsilon_\theta(x_t,t,\varnothing)+w\big(\varepsilon_\theta(x_t,t,c)-\varepsilon_\theta(x_t,t,\varnothing)\big)\ }$$

| 符号 | 含义 |
|---|---|
| $c$ | 条件（CLIP 文本嵌入 / 类别标签）；$\varnothing$ 为「空提示 / 无条件」 |
| $w$ | guidance scale；**$w=1$ 等于纯条件、无外推** |
| 训练 | 以约 **10% 概率**把 $c$ 置为 $\varnothing$（讲义/录像摘要口径；有资料写 50%，属不同实现，标「约」） |
| 代价 | 每步要跑**两次**网络（cond + uncond） |

**$w$ 的典型取值**（多来源一致，C 层）：**7.5 是 Stable Diffusion 默认甜点**；常用区间 **7–15**；DALL·E 2 约 $w\approx4$；SDXL 约 5.0–7.5。$w>10$ 开始过饱和、出现伪影并损失多样性；$w=1$ 多样但常跑题。

**手算**（教学示例，来自 skillbyai）：取 $\varepsilon_{uncond}=(0.10,-0.20,0.05)$，$\varepsilon_{cond}=(0.30,-0.10,0.00)$，差 $d=(0.20,0.10,-0.05)$：
- $w=1$：$(0.30,-0.10,0.00)$ = 纯条件预测 ✓
- $w=3$：$(0.10,-0.20,0.05)+3d=(0.70,\,0.10,\,-0.10)$
- $w=7.5$：$(0.10,-0.20,0.05)+7.5d=(1.60,\,0.55,\,-0.325)$

可见 $w$ 把「文字带来的差异」越放越大，也越容易冲出合理数值范围。

> **记号差异（重要）**：2025 录像 / 2026 讲义在 rectified flow 里写成 $v_{CFG}=v_y+w\,(v_y-v_0)$（$v_y$ 有条件、$v_0$ 无条件）。展开 $=(1+w)v_y-w v_0$，等价于标准式把 guidance scale 记成 $1+w$ —— **同一思想、相差一个常数 1**，读材料时别以为是两套公式。

**Classifier Guidance**（被 CFG 取代的前身，补充）：额外训一个带噪分类器 $p_\phi(c\mid x_t)$，用 $\nabla_{x_t}\log p_\phi(c\mid x_t)$ 平移去噪均值；缺点是需另训模型、且分类器要在噪声图上鲁棒。

---

## 9. Latent Diffusion 与文生图的条件注入（录像主讲）

### 9.1 为什么要在 VAE 潜空间做扩散

**直白解释**：在 $512\times512$ 像素上跑 1000 步 U-Net，每步都要处理 78 万个数，太贵。先训一个 VAE 把图压成小 latent，**扩散全程在小 latent 上做**，最后用 decoder 一次性还原成像素。

$$z_0=\mathcal{E}(x),\quad \hat x=\mathcal{D}(z_0),\qquad L_{LDM}=\mathbb{E}_{z_0,t,\varepsilon,c}\big\|\varepsilon-\varepsilon_\theta(z_t,t,c)\big\|^2$$

**手算（Stable Diffusion 配置，C 层）**：$512\times512\times3=786\,432$ 个数 → $64\times64\times4=16\,384$ 个数，压缩倍数 $=786432/16384=\mathbf{48\times}$；按空间像素算是 $512^2/64^2=\mathbf{64\times}$。这个倍数**乘到每一个去噪步上**，所以 1000 步省下的算力是同一量级。autoencoder 下采样因子 $f=8$，U-Net 约 **860 M 参数**（SD v1.5，C 层）。

> 这里正是 L13 的 VAE「复活」的地方：**VAE 不再是主角，而是压缩器**。有的实现还给它加一点 GAN 的对抗/感知损失修清晰度 —— GAN 也以零件形式回归。

### 9.2 条件注入：cross-attention + CLIP text encoder

**直白解释**：文字先过一个**冻结的**文本编码器变成一串向量；去噪 U-Net 在每个尺度用 **cross-attention** 去「读」这些向量：空间特征当 Query，文字嵌入当 Key / Value，于是每个像素位置都能挑出与自己最相关的词。

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V,\quad Q=W_Q\varphi(z_t),\ K=W_K\tau_\theta(y),\ V=W_V\tau_\theta(y)$$

| 组件 | 典型配置（C 层 / 补充） |
|---|---|
| 文本编码器 | SD v1.x：CLIP **ViT-L/14**（77 token、768 维）；v2：OpenCLIP ViT-H/14；SDXL：双编码器拼到 2048 维 |
| 注入位置 | U-Net 的 $32^2$ / $16^2$ / $8^2$ 分辨率上的 self-attn + cross-attn 块 |
| 去噪器 | U-Net（DDPM~SD2）或 **DiT**（Diffusion Transformer，Peebles & Xie 2022；讲义录像提到） |
| 视频扩散 | 序列长度比图像 token 长几个数量级 → 稀疏注意力 / 时序分解；提到 Sora、Veo（录像摘要，B 层） |

---

## 10. 2026 讲义 / 2025 录像的主线：rectified flow（版本差异主体）

> 这一节是**录像与讲义真正讲的扩散版本**，与第 4–6 节的 DDPM 记号不同，务必分清。

**直白解释**：不再讲「马尔可夫链一点点加高斯噪声」，改成最朴素的一句话——**在「数据 $x\sim p_{data}$」和「噪声 $z\sim p_{noise}$」之间连一条直线，取线上一点 $x_t$，让网络预测这条线的方向（速度 $v=z-x$）**。生成时从 $z$ 出发，沿预测速度反向走约 50 步就到数据。（依据 Liu et al. 2022 / Lipman et al. 2022 Flow Matching，讲义 slide 45。）

$$x_t = (1-t)\,x + t\,z,\qquad v = z - x,\qquad \mathcal{L}=\mathbb{E}_{t,x,z}\big\|f_\theta(x_t,t)-v\big\|_2^2,\quad t\sim\mathrm{Uniform}(0,1)$$

**手算**：$x=0.8,\ z=-0.4,\ t=0.5$ → $x_t=0.5(0.8)+0.5(-0.4)=0.2$，$v=-0.4-0.8=-1.2$。生成取 50 步，$\Delta t=1/50=0.02$，每步 $x\leftarrow x+ f_\theta(x_t,t)\,\Delta t$（时间反向时符号相应调整），从 $x_1=-0.4$ 走回 $x_0\approx0.8$。

| | 经典 DDPM（第 4–6 节 / A3） | Rectified flow（2026 讲义 / 录像） |
|---|---|---|
| 时间方向 | $t=0$ 数据 → $t=T$ 噪声 | 讲义记 $t=0$ 数据 → $t=1$ 噪声 |
| 路径 | 高斯噪声逐步累积（弯曲） | 数据↔噪声**直线插值** |
| 预测目标 | 噪声 $\varepsilon$（或 $x_0$、$v$） | 速度 $v=z-x$ |
| 步数 | $T=1000$（DDIM 可 50） | 约 **50** |
| 记号 | $\bar\alpha_t,\beta_t$ | $a(t),b(t)$ |

**广义框架**（讲义 slides 110–115）统一二者：$x_t=a(t)x_0+b(t)\varepsilon$，要求 $a(0)=b(1)=1$、$a(1)=0$、$\sigma(1)$ 足够大能淹没信号；预测目标由 $(c,d)$ 选择：x-预测 $(1,0)$、$\varepsilon$-预测 $(0,1)$、$v$-预测 $(b(t),-a(t))$。VP / VE 只是 $a,b$ 的不同取法。**A3 起始代码注释里的 `x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·noise` 就是 VP 型 $a=\sqrt{\bar\alpha_t},\ b=\sqrt{1-\bar\alpha_t}$，默认 `pred_noise`** —— 这就是从录像回到作业的桥。

**讲义结尾（slides 119–120，据解读）**：自回归太慢是「在原始像素上」慢，但在**离散 latent** 上很好用 —— 用 encoder 把图变成 $H/D\times W/D$ 的整数网格，对这串 token 做自回归，再 decode（VQ-VAE / VQ-VAE-2 / Taming Transformers）。至此四种范式全部回收为零件。

---

### 10.5 扩散怎么评估：FID、bpd 与「质量-成本」曲线

**直白解释**：扩散没有像 GAN 那样一条能看的 loss 曲线，所以必须靠**外部指标**判断好坏。最常用的是 **FID**（生成图与真图的特征分布距离，越小越好）；能算似然的还能报 **bpd**（见 L13 §10.4 的定义 $\text{bpd}=\text{NLL}/(D\ln2)$）。

| 指标 | 测什么 | 方向 | 扩散能不能报 |
|---|---|---|---|
| **FID** | Inception 特征上真/假分布的 Fréchet 距离 | 越小越好 | ✅ 主流做法 |
| **bpd** | 似然（每维多少 bit） | 越小越好 | ⚠️ 扩散有变分下界，**报的是上界/下界**，不能与 AR 精确值直接比 |
| **IS** | 清晰度 × 多样性 | 越大越好 | ✅ 但不测「像不像真分布」 |
| 采样步数 | 不是质量指标，是**成本** | 越小越好 | — |

**「质量-成本」曲线是扩散特有的评估视角**：同一个模型，把采样步数从 1000 降到 50（DDIM）、20（DPM-Solver）、1（蒸馏），**每一步都在拿质量换延迟**。所以报 FID 时**必须同时报步数**，否则数字没有意义 —— 「FID 3.2，1000 步」和「FID 3.4，50 步」是完全不同的两件事。

**手算成本**：$T=1000$、单步 U-Net 前向 20 ms → 约 **20 s/图**；DDIM 50 步 → 约 **1 s/图**；LDM 再乘 48× 的 latent 压缩 → 约 **20 ms/图**量级。三者叠加就是今天文生图服务能做到秒级出图的原因。

> **注意 bpd 的口径陷阱**（与 L13 §10.4 呼应）：扩散报出的似然是**变分下界**，VAE 同样是下界，两者都天然偏大，**只有 AR 的精确 $\log p(x)$ 是可以当基准的**。看到论文里扩散的 bpd 时，不要直接和 AR 的 bpd 比大小。

**A3 视角的评估**：作业里通常不报 FID，而是用**噪声预测的 MSE** 验证实现正确 —— 在固定 $x_0$ 与固定 $\varepsilon$ 下，训好的 $\varepsilon_\theta(x_t,t)$ 应逼近 $\varepsilon$，画一张「$t$ vs MSE」的曲线，形状随 $t$ 单调上升即说明实现无误。

## 11. A3 的 DDPM + U-Net（与 L9 的直接复用）

| 文件 | 作用 | 关联讲次 |
|---|---|---|
| `DDPM.ipynb` | Q3 主笔记本：实现前向加噪、训练 $\varepsilon_\theta$、采样 | **本讲 / L14** |
| `unet.py` | 去噪网络 backbone | **直接复用 L9 的 U-Net**（encoder 下采样 + decoder 上采样 + **skip connection**） |
| `gaussian_diffusion.py` | 调度与损失；注释即第 4.2 式；默认 `pred_noise`、可选 `pred_x_start` | 广义框架的 VP 特例 |

**U-Net 相对 L9 版加的三样**（C 层，来自 DDPM 论文 / 开源实现）：① **timestep sinusoidal embedding** 注入每个残差块（同一网络处理所有噪声级）；② **self-attention** 放在 $16\times16$ 等低分辨率；③ **GroupNorm** 替代 BatchNorm。**L9 的 skip connection 原封不动** —— 因为去噪要求输出与输入同尺寸、且要把高分辨率细节送回 decoder，和语义分割的诉求完全一致。

> 这条是用户已确认的关联：**L9 的 U-Net 在 A3 的 DDPM 起始代码 `unet.py` 里复用。**

---

## 12. 一页速查表（公式与关键数字汇总）

| 主题 | 公式 | 关键数字 |
|---|---|---|
| 单步加噪 | $q(x_t\mid x_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}x_{t-1},\beta_t I)$ | $\beta_t\in(0,1)$ |
| 记号 | $\alpha_t=1-\beta_t,\ \bar\alpha_t=\prod_{s=1}^t\alpha_s$ | $\bar\alpha_0=1,\ \bar\alpha_T\approx0$ |
| **一步到位** | $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ | $q(x_t\mid x_0)=\mathcal{N}(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$ |
| 反向均值 | $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\big)$ | $\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$ |
| **简化损失** | $L_{simple}=\mathbb{E}\|\varepsilon-\varepsilon_\theta(x_t,t)\|^2$ | 训练 4 步：取 $x_0$、采 $t$、采 $\varepsilon$、算 MSE |
| score 联系 | $s_\theta=-\varepsilon_\theta/\sqrt{1-\bar\alpha_t}$ | — |
| Linear 调度 | $\beta_t:\ 10^{-4}\to0.02$ | **$T=1000$**（Ho 2020 / A3） |
| Cosine 调度 | $\bar\alpha_t=f(t)/f(0),\ f=\cos^2(\frac{t/T+s}{1+s}\frac{\pi}{2})$ | $s=0.008$（iDDPM 2021） |
| **DDIM** | 确定性非马尔可夫采样 | **50–100 步**（vs 1000） |
| **CFG** | $\hat\varepsilon=\varepsilon_{uncond}+w(\varepsilon_{cond}-\varepsilon_{uncond})$ | **$w=7.5$ 默认**，常用 7–15；训练 drop≈10% |
| Rectified flow | $x_t=(1-t)x+tz,\ v=z-x$，$\mathcal{L}=\|f_\theta-v\|^2$ | 约 **50 步**（2026 讲义） |
| 广义框架 | $x_t=a(t)x_0+b(t)\varepsilon$ | x/$\varepsilon$/$v$ 预测 = $(c,d)$ 取 $(1,0)/(0,1)/(b,-a)$ |
| Latent Diffusion | $L_{LDM}=\mathbb{E}\|\varepsilon-\varepsilon_\theta(z_t,t,c)\|^2$ | $f=8$：$512^2\!\times\!3\to64^2\!\times\!4$，**48×/64×**；U-Net≈860 M |
| cross-attention | $\mathrm{softmax}(QK^\top/\sqrt d)V$，$Q$=latent、$K,V$=文本 | CLIP ViT-L/14，77 token / 768 维 |
| 代价 | 每张图 = T 次网络前向 | 采样慢是扩散**主要代价** |
| 训练 vs 采样 | 训练每 batch 1 次前向；采样每图 $T$ 次 | 见 §5.1 |
| DDIM 更新 | $x_{t-1}=\sqrt{\bar\alpha_{t-1}}\hat x_0+\sqrt{1-\bar\alpha_{t-1}}\varepsilon_\theta$ | 去掉 $\sigma_t z$ → 确定性 |
| linear 衰减 | $\bar\alpha_t<0.5$ 首次在 $t\approx260$；$<0.01$ 在 $t\approx674$ | 后 33% 步近空转 |
| 评估 | FID（↓）必报步数；bpd 是变分下界 | 见 §10.5 |

---

## 13. 横向对照表（四类生成模型 + 采样器）

| 维度 | AR（PixelCNN） | VAE | GAN | **扩散** |
|---|---|---|---|---|
| 优化目标 | 精确 $\log p(x)$ | ELBO 下界 | minmax 博弈 | 去噪 MSE / VLB |
| 能否算 $p(x)$ | ✅ 精确 | 近似 | ❌ | ❌（有 ELBO/score/SDE 解释） |
| 采样方式 | 逐像素 | 一次解码 | **一次前向** | **迭代 T 次** |
| 采样速度 | 最慢 | 快 | 最快 | **慢（主要代价）** |
| 样本质量 | 清晰 | 糊 | 清晰 | **清晰 + 多样性好** |
| 训练稳定性 | 稳 | 稳 | **不稳** | **稳**（无对抗、无 loss 曲线问题） |
| latent 结构 | 无 | ✅ 连续、可插值、解缠 | ✅ 平滑可插值 | （LDM 借 VAE latent） |
| 可控性 | 弱（需另训 class-conditional） | $p(x\mid y)$：编码解码都加 | $G(z,y)$、$D(x,y)$ | **CFG / cross-attn，最强可控** |
| 讲义点名的死穴 | "Too slow on raw pixels" | "重建与先验两项互相拉扯" | "无 loss 曲线、不稳、难 scale" | **"采样慢"**（$T$ 次前向） |

**扩散内部采样器对照**：

| 采样器 | 步数 | 确定性 | 备注 |
|---|---|---|---|
| DDPM | 1000 | ❌ 随机 | 原始、最慢、质量基线 |
| DDIM | 50–100 | ✅ | 可复现、可插值、无需重训 |
| DPM-Solver | 10–20 | ✅ | ODE 高阶（补充） |
| Rectified flow | ≈50 | ✅ | 2026 讲义主线 |
| 蒸馏 / Consistency | 1–8 | ✅ | 以质量换延迟（补充） |

**一句话**：**扩散用「训练稳 + 质量高 + 可控性强」换掉了「采样快」；其余所有工程零件（DDIM、LDM、CFG、蒸馏）几乎都是在还这笔债。**

---

## 14. 常见坑 / 易错点

1. **把课堂内容和作业内容搞混**：2025 录像 P14 主讲 **rectified flow**，`DDPM` 字样不在字幕里；**A3 要你实现的却是 DDPM**。两者靠讲义「广义 diffusion」框架（slides 110–115）对齐，别拿录像的 $a(t),b(t)$ 去对 A3 的 $\bar\alpha_t$ 而以为教材错了。
2. **以为前向加噪也要训 / 也要迭代 $t$ 次**：前向是**固定的、已知的高斯过程**，一步到位式让训练能直接采任意 $t$；要学的只有反向去噪网络。
3. **把 $\beta_t$ 与 $\bar\alpha_t$ 混用**：$\alpha_t=1-\beta_t$ 是**单步**保留比例，$\bar\alpha_t=\prod_{s\le t}\alpha_s$ 是**累积**；一步到位式里出现的是 $\bar\alpha_t$，写成 $\alpha_t$ 整个数值就错。
4. **忘了方差守恒**：单步是 $\sqrt{1-\beta_t}x_{t-1}+\sqrt{\beta_t}\varepsilon$，系数平方和为 1；直接写 $x_{t-1}+\beta_t\varepsilon$ 会让图像越来越亮/方差爆炸。
5. **以为 $\varepsilon$-预测和输出图像同「含义」**：$\varepsilon_\theta$ 输出的是与 $x_t$ 同形的**噪声张量**，不是图像；要靠 $\mu_\theta$ 公式（或直接反解 $x_0$）才回到像素。
6. **把 CFG 的 $w=1$ 当成「无引导」**：$w=1$ 恰好是**纯条件预测**，真正「无条件」是 $w=0$；录像的 $v_y+w(v_y-v_0)$ 记号与标准式差一个常数 1，别据此处判两套公式矛盾。
7. **以为 CFG 不增加推理成本**：每步要跑 cond + uncond **两次**网络，实际把采样成本约翻倍。
8. **把 Latent Diffusion 的压缩倍数说成 8×**：下采样因子 $f=8$ 是**每边**；按元素数是 **48×**、按空间像素是 **64×**，且这个倍数乘到每一步上。
9. **以为 DDIM 需要重新训练**：它复用同一个 $\varepsilon_\theta$，只改采样规则（非马尔可夫 / 确定性），所以能直接跳步加速。
10. **把 cosine 调度的 $s=0.008$ 当成讲义原文数字**：来自 iDDPM 论文（C 层），讲义/录像只讲「偏重中间噪声的调度」这一思想（B 层）。
11. **以为扩散能显式算 $p(x)$**：它在分类树里是**隐式密度 · 间接采样**；ELBO / score / SDE 是三种「解释」，不等于能便宜地求出似然值。
12. **把「采样慢」当成小毛病**：1000 步 ≈ 1000 次完整 U-Net 前向，是扩散相对 GAN 的本质代价，也是 DDIM / LDM / 蒸馏全部存在的理由。
13. **以为 linear 调度「前 20% 步就是纯噪声」**：实测 $t=200$ 时 $\bar\alpha_t=0.659$、信号系数仍 0.812，图像主体结构还在；$\bar\alpha_t<0.01$ 要到 $t\approx674$（前 67%）才出现。正确表述是「**中段掉信息最快、后 33% 步近空转**」。
14. **报 FID 却不报采样步数**：扩散的 FID 与步数强绑定（步数越少质量越低），只报数字没有意义。
15. **拿扩散/VAE 的 bpd 与 AR 的 bpd 直接比**：前两者报的是**变分下界**，天然偏大，只有 AR 的精确 $\log p(x)$ 是基准。

---

## 15. 自测题（17 道，每题附完整答案）

**Q1｜写出单步前向加噪与一步到位公式，并说明为什么一步到位对训练是必需的。**
> $q(x_t\mid x_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}x_{t-1},\beta_t I)$，即 $x_t=\sqrt{1-\beta_t}x_{t-1}+\sqrt{\beta_t}\varepsilon$。记 $\alpha_t=1-\beta_t,\bar\alpha_t=\prod_{s=1}^t\alpha_s$，反复代入并合并高斯得 $q(x_t\mid x_0)=\mathcal{N}(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$，即 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$。训练需随机采 $t$ 再构造 $x_t$；若只能靠迭代 $t$ 次加噪，一个 batch 的代价会随 $t$ 线性增长且无法并行，训练不可行。

**Q2｜手算 linear 调度前两步的 $\bar\alpha_t$ 与 $x_2$ 系数。**
> $\beta_1=10^{-4},\beta_T=0.02,T=1000$，步长 $0.0199/999\approx1.992\times10^{-5}$。$\alpha_1=0.9999$，$\beta_2\approx1.1992\times10^{-4}$、$\alpha_2\approx0.99988008$，$\bar\alpha_2\approx0.99978009$。故 $x_2=\sqrt{0.99978}x_0+\sqrt{0.00021991}\varepsilon\approx0.99989x_0+0.01483\varepsilon$，噪声系数仅约 0.015，说明早期几乎无损。

**Q3｜推导 $\mu_\theta$ 为什么长这样，并写出 $\tilde\beta_t$。**
> 由 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon$ 反解 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\varepsilon)/\sqrt{\bar\alpha_t}$；已知真实后验 $q(x_{t-1}\mid x_t,x_0)$ 的均值为 $\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_0+\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_t$，把 $x_0$ 用 $\varepsilon_\theta$ 代入化简即得 $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\big)$。方差 $\tilde\beta_t=\beta_t\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$（Ho 2020 固定为常量，不训）。

**Q4｜写出 $L_{simple}$ 与训练四步，说明它相对完整 VLB 改了什么。**
> $L_{simple}=\mathbb{E}_{t,x_0,\varepsilon}\|\varepsilon-\varepsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\varepsilon,t)\|^2$。四步：取 $x_0\sim$ 数据集、均匀采 $t$、采 $\varepsilon\sim N(0,I)$、造 $x_t$ 后算噪声预测 MSE。完整 VLB 是各步 KL 的加权和，Ho 2020 发现**去掉那套权重、直接等权 MSE** 反而样本质量更好——即「更简单但更有效的加权」。

**Q5｜$\varepsilon$-预测与 score matching 的关系是什么？**
> $s_\theta(x_t,t)\approx\nabla_{x_t}\log q(x_t)=-\frac{\varepsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}$。因为 $q(x_t\mid x_0)$ 是高斯的，其 score 正比于 $-(x_t-\sqrt{\bar\alpha_t}x_0)/(1-\bar\alpha_t)=-\varepsilon/\sqrt{1-\bar\alpha_t}$。所以「预测噪声」=「学每个噪声级的 score」，这是 DDPM 与 Song & Ermon 2019 的等价性，也是讲义三种观点之一。

**Q6｜linear 与 cosine 调度差在哪？手算 cosine 两端。**
> linear 的 $\beta_t$ 均匀线性上升，前期信息毁得太快，近纯噪声的空转步多；cosine 用 $\bar\alpha_t=f(t)/f(0)$、$f(t)=\cos^2(\frac{t/T+s}{1+s}\frac{\pi}{2})$，两端变化慢、中间信息损失更均匀，低分辨率 FID 更好。$t=0$：$f(0)=\cos^2(\frac{s}{1+s}\frac{\pi}{2})\approx\cos^2(0.0125)\approx0.99984\Rightarrow\bar\alpha_0\approx1$；$t=T$：$f(T)=\cos^2(\pi/2)=0\Rightarrow\bar\alpha_T=0$。$s=0.008$ 防止起点 $\beta_t$ 过小。

**Q7｜DDIM 为什么能 50 步出图、且不用重训？给出加速倍数。**
> DDIM 构造与 DDPM **同一训练目标**的非马尔可夫反向过程，把采样改成确定性更新，只需在 $t$ 的一个子序列（如 50 个时刻）上调用同一个 $\varepsilon_\theta$，因此无需重训且同种子可复现、可插值。$1000/50=\mathbf{20\times}$ 加速。

**Q8｜手算 CFG：给定 $\varepsilon_{uncond}=(0.10,-0.20,0.05)$、$\varepsilon_{cond}=(0.30,-0.10,0.00)$，求 $w=1,3,7.5$。**
> $d=\varepsilon_{cond}-\varepsilon_{uncond}=(0.20,0.10,-0.05)$。$w=1$：$(0.30,-0.10,0.00)$（纯条件）；$w=3$：$(0.70,0.10,-0.10)$；$w=7.5$：$(1.60,0.55,-0.325)$。可见 $w$ 线性放大「文字带来的差异」，过大时数值冲出合理范围 → 过饱和伪影。$w=1$ 是无外推而非无引导；真正无条件需 $w=0$。

**Q9｜为什么 Classifier-Free Guidance 要「训练时随机丢条件」？每步代价是什么？**
> 因为推理要把 $\varepsilon_{cond}$ 与 $\varepsilon_{uncond}$ 相减，需要同一个网络同时具备两种能力；训练时以约 10% 概率把 $c$ 置 $\varnothing$，网络就学会了无条件分支，无需另训分类器或第二张网络。代价是每步跑两次前向（cond + uncond），采样成本约翻倍。

**Q10｜算 Latent Diffusion 的压缩比，并解释为什么省的是「每一步」的算力。**
> $512\times512\times3=786\,432$，$64\times64\times4=16\,384$，元素比 $786432/16384=\mathbf{48\times}$；空间比 $512^2/64^2=\mathbf{64\times}$（$f=8$ 每边）。因为扩散要在**每个去噪步**都过一次 U-Net，压缩直接乘到全部 $T$ 步上，所以总节省是同一量级，而不是只在首尾各一次。

**Q11｜写出 cross-attention 条件注入的 Q/K/V 来源，并说明为什么 Q 是 latent。**
> $Q=W_Q\varphi(z_t)$ 来自**空间 latent 特征**，$K=W_K\tau_\theta(y)$、$V=W_V\tau_\theta(y)$ 来自**冻结文本编码器的嵌入**；$\mathrm{Attention}=\mathrm{softmax}(QK^\top/\sqrt d)V$。Q 取 latent，是因为要由「每个空间位置」主动去文本序列里挑相关词，实现逐位置的语义注入；反过来会让文字去查像素，逻辑不成立。

**Q12｜写出 rectified flow 的训练目标与一个手算，并说明它与 DDPM 的三处记号差异。**
> $x_t=(1-t)x+tz,\ v=z-x,\ \mathcal{L}=\mathbb{E}\|f_\theta(x_t,t)-v\|^2$，$t\sim U(0,1)$。手算：$x=0.8,z=-0.4,t=0.5\Rightarrow x_t=0.2,\ v=-1.2$；50 步、$\Delta t=0.02$，从 $x_1=-0.4$ 反向走回 $x_0\approx0.8$。三处差异：① 时间 $t\in[0,1]$ 连续 vs DDPM 的离散 $1..T$；② 直线插值 vs 高斯噪声累积；③ 预测速度 $v$ vs 预测噪声 $\varepsilon$（步数约 50 vs 1000）。二者由广义框架 $x_t=a(t)x_0+b(t)\varepsilon$ 统一，VP 特例即 $a=\sqrt{\bar\alpha_t},b=\sqrt{1-\bar\alpha_t}$。

**Q13｜把扩散与 AR/VAE/GAN 对照，解释「采样慢」为何是主要代价、以及四个工程零件分别在还哪笔债。**
> 对照见第 13 节表：扩散训练稳、质量高、可控强，但采样需 T 次前向，而 GAN/VAE 只需一次。**DDIM / DPM-Solver** 直接减少步数；**Latent Diffusion** 缩小每步的张量；**CFG** 提升可控性但让每步翻倍；**蒸馏 / Consistency** 把多步压到 1–8 步。四者几乎都是围绕「迭代采样太贵」这一原罪做文章。

**Q14｜写出 DDPM 的完整采样循环，并说明它与训练循环在「前向次数」上的差别。**
> 采样：$x\sim\mathcal{N}(0,I)$，然后 $t$ 从 $T-1$ 递减到 $0$：先算 $\varepsilon_\theta(x,t)$，再用 $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\big)$ 得到均值，$t>0$ 时加 $\sqrt{\tilde\beta_t}z$，$t=0$ 直接取均值。**训练**每个 batch 只前向 **1 次**（随机采 $t$、用一步到位式造 $x_t$）；**采样**每张图要前向 **$T=1000$ 次**，且步与步串行（$t$ 递减、每步输入依赖上一步输出）。这就是「训练便宜、采样昂贵」的不对称来源。

**Q15｜DDIM 为什么不用重训就能加速？它的确定性从哪来？**
> DDIM 复用**同一个** $\varepsilon_\theta$、**同一个训练目标**（$L_{simple}$），只改采样规则：把 DDPM 后验里的随机项 $\sigma_t z$ 换成由 $\varepsilon_\theta$ 决定的确定性表达式 $x_{t-1}=\sqrt{\bar\alpha_{t-1}}\hat x_0+\sqrt{1-\bar\alpha_{t-1}}\varepsilon_\theta$。因为不再注入新随机数 $z$，同一噪声起点必然走到同一终点 → 可复现、可做 latent 插值；再把采样时刻限制在 $T$ 的一个子序列上（如 1000 取 50），步数降到 $S$ 即得 $1000/50=20\times$ 加速。

**Q16｜linear 调度在 $t=200$ 和 $t=1000$ 时信号还剩多少？为什么「前 20% 步就是纯噪声」是错的？**
> $T=1000$、$\beta:10^{-4}\to0.02$ 下递推得 $\bar\alpha_{200}=0.659$，信号系数 $\sqrt{\bar\alpha_{200}}=0.812$ —— **信号仍占 81%**，图像主体结构清晰可见；$\bar\alpha_{1000}\approx4.04\times10^{-5}$，信号系数仅 0.0064，才是纯噪声。门槛：$\bar\alpha_t<0.5$ 首次出现在 $t\approx260$（前 26%），$\bar\alpha_t<0.01$ 首次在 $t\approx674$（前 67%）。所以正确说法是「**中段（26%~50%）信息掉得最快，后 33% 的步近乎在纯噪声上空转**」，这才是 cosine 调度要修的问题。

**Q17｜扩散模型的 FID 为什么必须同时报采样步数？bpd 又有什么口径陷阱？**
> 因为扩散的 FID 与步数强绑定：同一个模型，1000 步与 50 步（DDIM）的 FID 差一大截，步数越少质量越低 —— 报数字不报步数就没有可比性（见 §10.5 的「质量-成本」曲线）。bpd 的陷阱是：扩散报出的是**变分下界**（与 VAE 同类），天然大于真实 NLL，**不能与 AR 的精确 $\log p(x)$ 直接比大小**；只有 AR 的 bpd 是可当基准的（与 L13 §10.4 呼应）。

---

## 16. 与前后讲衔接

| 关联 | 具体指向 | 说明 |
|---|---|---|
| **L9 → 本讲 / A3** | L9 的 **U-Net**（语义分割跳接 encoder-decoder） | **在 A3 的 DDPM 起始代码 `unet.py` 里直接复用**为去噪网络，另加 timestep embedding、self-attention、GroupNorm；去噪与分割都要求「输出同尺寸 + 高分辨率细节回传」 |
| **L13 → 本讲** | 分类树最后一格「隐式·间接采样」、AR 太慢的预告 | L13 结尾预告扩散；本讲把 VAE（压缩器）、GAN（decoder 对抗损失）、AR（离散 latent）全部收编为零件 |
| **L12 → L13 → 本讲** | L12 自监督的**补洞任务用到了对抗损失** | 该损失要到 L13 的 GAN 才讲清；本讲 LDM 的 autoencoder 也用感知/对抗损失修清晰度，是同一思想的第二次出现 |
| **本讲 → L16** | **L16 的文生图模型需要 L14 的扩散模型** | CLIP text encoder + cross-attention + CFG + Latent Diffusion 正是 L16 视觉语言/文生图的底座；L13 的 $p(x\mid y)$ 是它的概率原型 |
| **本讲 → A3** | Q3 `DDPM.ipynb`、`unet.py`、`gaussian_diffusion.py` | 课表把 A3 于 L13（05/15）放出，L14 讲完正好动手；**作业实现 DDPM，不是录像主讲的 rectified flow** |
| **L8 → 本讲** | Transformer / sinusoidal positional embedding | timestep embedding 与 DiT 去噪器都复用第 8 讲的位置编码与注意力 |
| **L4 → 本讲** | 反向传播 | 体渲染式去噪链、score/SDE 观点、以及 L15 的可微渲染都靠端到端反传 |

---

## 17. 官方资源与论文链接

| 类别 | 链接 |
|---|---|
| 官方 2025 / 2026 课表 | https://cs231n.stanford.edu/2025/schedule.html ／ https://cs231n.stanford.edu/schedule.html |
| L14 讲义（2026 / 2025） | https://cs231n.stanford.edu/slides/2026/lecture_14.pdf ／ https://cs231n.stanford.edu/slides/2025/lecture_14.pdf |
| 逐讲解读（版本差异主要来源） | http://quidproquo.cc/posts/ai/2026-09-30-cs231n-generative-models-diffusion ／ https://tuananhbui89.github.io/blog/2025/cs231n-2025-lec14 |
| A3 作业 | https://cs231n.github.io/assignments2026/assignment3/ （起始代码含 `unet.py`、`gaussian_diffusion.py`） |
| DDPM | Ho, Jain & Abbeel, 2020 — https://arxiv.org/abs/2006.11239 |
| DDIM | Song, Meng & Ermon, 2020/2021 — https://arxiv.org/abs/2010.02502 |
| iDDPM（cosine 调度） | Nichol & Dhariwal, 2021 — https://arxiv.org/abs/2102.09672 |
| Classifier-Free Guidance | Ho & Salimans, 2022 — https://arxiv.org/abs/2207.12598 |
| Latent Diffusion / Stable Diffusion | Rombach et al., 2022 — https://arxiv.org/abs/2112.10752 |
| Score / SDE | Song & Ermon 2019 — https://arxiv.org/abs/1907.05600 ／ Song et al. 2021 — https://arxiv.org/abs/2011.13456 |
| Flow Matching / Rectified Flow | Lipman et al. 2022 — https://arxiv.org/abs/2210.02747 ／ Liu et al. 2022 — https://arxiv.org/abs/2209.03003 |
| DiT | Peebles & Xie, 2022 — https://arxiv.org/abs/2212.09748 |
| 讲义推荐 | Sander Dieleman, *Perspectives on Diffusion* |
| 2025 公开录像 | Stanford Online YouTube 播放列表 Spring 2025 Lecture 14 |

---

## 18. 准确性边界与版本差异

### 18.1 必写声明

> **该分 P 无公开字幕，属依官方材料的知识点体系梳理，非逐字稿。** B 站 P14 没有可逐句对照的公开中文字幕；本文「录像讲了什么」来自 quidproquo 对 Stanford Online **YouTube 官方 2025 录像英文字幕**的核对（2026-10-10）、summarizeyoutubevideo / tuananhbui89 等第三方摘要，再与两版讲义、课表、A3 起始代码交叉印证。它不是逐字转写，也不保证与 B 站画面每一秒一一对应。

### 18.2 三方版本差异清单（本讲最关键）

| 内容 | 课表 | 2025 录像 P14（1:12:09） | 2026 讲义 `lecture_14.pdf`（122 页） | 本笔记 |
|---|---|---|---|---|
| GAN 回顾 / discriminator / StyleGAN | ❌ 未列（列在 L13） | ✅ 字幕有 | ✅ **前 35 页** | L13 第 9–10 节 |
| Diffusion 总主题 | ✅ 唯一子题 | ✅ | ✅ slide 36 起 | 全文 |
| **rectified flow / flow matching** | ❌ 未点名 | ✅ **主讲**（约 50 步、$v=z-x$） | ✅ 主线（slide 37 起） | **第 10 节** |
| **经典 DDPM 数学**（$q$、$\bar\alpha_t$、$\varepsilon$-预测、$L_{simple}$、$T=1000$） | ❌ | **❌ 字幕无 DDPM / DCGAN** | 只作为广义框架的 VP 特例（slides 110–115） | **第 4–6 节，标注「A3 / Ho 2020 补全」** |
| CFG / latent diffusion / DiT / 视频扩散 | ❌ | ✅ 字幕有 | ✅ | 第 8–9 节 |
| 三种数学观点 / 广义框架 / 离散 latent 上的 AR | ❌ | 部分 | ✅ slides 110–120 | 第 7、10 节 |
| linear/cosine 具体数值、$w=7.5$、$f=8$、860 M 参数 | ❌ | 只讲思想 | 只讲思想 | **C 层「补充内容」，标「约 / 典型值」** |
| DDIM 确定性更新公式、采样循环伪代码 | ❌ | 只讲「能加速」思想 | 泛指「DDIM」 | **C/D 层补充**（§5.1、§7.2），公式可自算复核 |
| 扩散的评估指标（FID 必报步数、bpd 口径） | ❌ | ❌ | ❌ | **补充内容**（§10.5） |

**年份差异**：用户给定的 **2025 课表日期 05/20（L14）**；WebFetch 实取的 **2026 官方课表为 05/19（L14）**，且 2026 版在 05/12 有随堂期中、05/15 是 Milestone 1、05/22 是 Milestone 2。日期按用户给定的 2025 口径填写。

### 18.3 数字来源分层

| 层级 | 例子 |
|---|---|
| **A. 官方直接核实** | 课表「Diffusion models」唯一子题、讲义链接格式、A3 于 05/15 放出、2026 课表 05/19 等日期（WebFetch 实取） |
| **B. 逐讲解读 + 字幕核对** | 录像 1:12:08、讲义 122 页 / 前 35 页 GAN / slide 36 起 / slide 37 警告 / 约 50 步 / 「字幕无 DDPM」 / slides 110–120 编号 —— **均据 quidproquo 解读，非本人下载 PDF 逐页校验** |
| **C. 经典论文 / 开源实现，可自行复核** | $T=1000$、$\beta:10^{-4}\!\to\!0.02$、$\bar\alpha_t$ 递推、$L_{simple}$、$\mu_\theta$、$s=0.008$、$w=7.5$、$f=8$ / 48× / 64×、U-Net 860 M、CLIP 77 token / 768 维、DDIM 50–100 步 |
| **D. 第三方摘要 / 补充** | Sora / Veo、logit-normal 调度、蒸馏步数、DiT FID 等 —— 仅作体系完整，不作讲义原文引用 |
| **E. 本轮补充（可自算复核）** | §6 的 $\bar\alpha_t$ 衰减表（$t=200$ 时 0.659、$t=1000$ 时 $4.04\times10^{-5}$，门槛 260 与 674）、§5.1 采样伪代码与 $\tilde\beta_t$ 手算、§7.2 的 DDIM 更新式 —— 数学已本地重算复核；**伪代码为教学写法，非讲义逐字内容** |

**未做 / 做不到的事**：未逐页下载 `lecture_14.pdf` PDF 校验页数（按用户指示，超时即改用解读文章）；未编造讲义页码或论文实验数字；「约 50 步」「drop≈10%」等在不同资料口径不一致处已保留「约」。**课表列了但录像/讲义未讲、或用户要求但录像未从该数学讲起的内容（经典 DDPM 全套、linear/cosine 数值、CFG 的 $\varepsilon$ 形式），已按 A3 与经典材料补全并逐节标注来源层级。**
