# 15-stable-diffusion · 目录清单与说明

> **论文**：Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR 2022. **arXiv:2112.10752v2 [cs.CV]**（2022-04-13；本地 PDF 页眉自标此版本）
> **任务来源**：LION Stage 1 精读 **[17]\***（带 `*` 为建议复现标记，第 8 周汇报），按仓库顺延取目录编号 `15`，对应小型复现 `code-tasks/14-diffusion-toy/`
> **任务类型**：精读（手册编号 [17]，**带 `*` 建议复现标记**）
> **完成日期**：2026-12-11
> **归档方式**：PDF 与 `_extracted.txt` 从工作区 `_sd/` 复制/抽取（PDF MD5 一致）；五件套与 `verify_sd.py` 为新建。**未修改其它目录**（注：核对期间曾运行 `14-diffusion-toy/verify_ddpm_toy.py`，它重跑主脚本改写了该目录 `metrics.json` 的 `wall_seconds` 与 `train.log` 时间戳，已按原内容还原为 6.0s 与原日志；本目录校验脚本只读不复跑）

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `精读笔记.md` | 主笔记：元信息 / 五段式对应 / §1 论文理解 / §2 核心方法与架构（VAE 感知压缩 f=4 / 潜空间扩散 / Denoising U-Net / §3.3 条件机制 concat vs cross-attention τθ）/ §3 实验（Table 1–3 逐表带页码）/ §4 创新点 / §5 局限 / §6 代码理解与小型复现 / §7 复盘 / §8 一句话总结 / §9 自测卡 20 题（约 37 KB） | ✅ |
| `事实核验表.md` | 逐数字 → 原文页码 + 摘录 + 核验值 + 是否通过；13 节，含 FID 四口径、PPT 错误修正、复现来源澄清、10 组回算与交叉一致性 | ✅ |
| `术语表.md` | 14 个核心术语（LDM / 感知压缩 / f=4 / latent diffusion / Denoising U-Net / cross-attention / τθ / β 调度 / DDIM / CFG / FID 等）＋近义易混补充 | ✅ |
| `汇报速查卡.md` | 60 秒电梯版 / 问题·方法·创新点·结果四部分 / 14 个必背数字 / 小型复现一句话口径 / 6 个坑 / 接口 / 追问预案 | ✅ |
| `verify_sd.py` | 从 `_extracted.txt` 逐页反读 + `metrics.json` 反读数字的校验脚本（8 文件存在性 + 45 页标记 + 题名/摘要/方法/Table 1–3 逐格 + headline 回算 + FID 口径反向断言 + 复现数字断言 + 章节完整性） | ✅ |
| `sd_2112.10752.pdf` | 原文（arXiv:2112.10752v2，45 页，40,842,586 字节，从 `_sd/` 复制） | ✅ 已归档 |
| `_extracted.txt` | PyMuPDF 按页抽取（每页前 `===== PAGE N =====`，101,657 字符），核数依据 | ✅ |
| （小型复现）`../../code-tasks/14-diffusion-toy/` | DDPM 前向加噪 / 单步去噪演示（不训练）：T=1000、β 线性 1e-4→0.02、ᾱ_T=4.04e-05、oracle 4.1e-06 vs naive 159.9、6.0s、34/34 PASS | ✅ |

## 关键数字速查（均已回原文核验）

- **题目/版本**：High-Resolution Image Synthesis with Latent Diffusion Models；**arXiv:2112.10752v2 [cs.CV], 13 Apr 2022**，CVPR 2022（P1；venue 为二手信息）。5 位作者，前两位共同一作（P1）。
- **动机**（P1–P2）：像素 DM 训练 **150–1000 V100 days**；50k 样本约 **5 天**；采样 **25–1000 步**。
- **感知压缩 f=4**（P1 Fig.1、P4、P21 Table 8）：256²→**64²×3**，|Z|=8192；**R-FID 0.58 / PSNR 27.43**；f=8 DALL-E R-FID 32.01、f=16 VQGAN 4.98；下采样因子集合 {1,2,4,8,16,32}，2M steps 后 LDM-1 vs LDM-8 FID 差 38。
- **方法**（P4–P5 §3.2/3.3）：Eq.(1)→Eq.(2) `L_LDM=E[‖ε−εθ(z_t,t)‖²]`；骨干 **time-conditional UNet [71]**；扩散 **1000 steps / linear**；条件注入 concat 或 cross-attention（**τθ(c)→K/V，latent→Q**，Eq.3）。
- **四个 FID 口径**（P6–P7）：
  - **2.95** = LSUN-Bedrooms 无条件 / LDM-4 / 200 DDIM steps（Table 1）——**不是 COCO 文生图**；
  - **4.02** = LSUN-Churches / LDM-8(KL) / 200 DDIM steps（Table 1）；
  - **12.63** = MS-COCO 256² 文生图 / LDM-KL-8-G / **1.45B** / LAION-400M / 250 DDIM / CFG s=1.5（Table 2；无引导 23.31）；
  - **3.60** = ImageNet 类条件 / LDM-4-G / 400M / 250 steps / CFG s=1.5（Table 3；无引导 10.56）。
- **其它结果**：CelebA-HQ LDM-4 **5.11**（500 steps）；FFHQ **4.98**（200 steps）；训练吞吐 0.11→0.35 samples/s、FID@2k 24.74→15.95、≥2.7× 加速 / FID ≥1.6× 改善（P8）；超分 FID 2.8†/4.8‡；inpainting big w/ ft 9.39/1.50（P9）。
- **小型复现**（metrics.json）：T=**1000**，β 线性 **1e-4→0.02**，ᾱ_1=0.9999、**ᾱ_T=4.04e-05**；oracle 最大 **4.1e-06** vs naive **0.010→159.9**（单调）；**6.0s**、limit 1080s、**34/34 PASS**。

## 三条必须带上的口径（与 `事实核验表.md` §12 对应）

1. **FID 2.95 不是 COCO 文生图**：2.95 = **LSUN-Bedrooms 无条件 / LDM-4 / 200 DDIM steps**（Table 1，P6）。此前 PPT 误写为「COCO 文生图 2.95」，本档案一律写对；COCO 文生图是 **12.63**（Table 2）。四个 FID（2.95/4.02/12.63/3.60）必须带「任务 × 数据集 × 模型 × 采样步数」四元组。
2. **β 端点出处**：**1e-4→0.02 出自 DDPM（arXiv:2006.11239）附录 C**，经小型复现反读；LDM 正文（P24 Table 12/13）只写 **linear + 1000 steps**，未写出端点数值。
3. **复现口径与耗时**：`14-diffusion-toy` 是 **DDPM 内核演示**，不训练 εθ、不做 1000 步采样、不复现 FID/IS；耗时 **6.0s 以 `metrics.json` 为准**（`results.md`/`readme.md` 的 1.8s 为文档不一致，重跑会变成 7.4s）。本档案校验脚本**只读** `metrics.json` 不重跑。

> 另有来源澄清：发表 venue「CVPR 2022」为二手信息，原文 P1–P45 未写 venue；小型复现基线论文是 DDPM 而非 LDM 正文（详见 `事实核验表.md` §12）。

## 如何核验

在本目录运行：

```bash
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_sd.py
```

脚本会逐条检查：8 个文件存在性与大小 → 45 页 `===== PAGE N =====` 标记 → P1 题名/作者/版本/摘要 headline → P3–P5 方法（f=H/h、Eq.1/2、τθ/QKV、Eq.3）→ P6–P7 Table 1–3 逐格数字 → headline 回算（f=4 压缩比、ᾱ_T 数量级、oracle/naive 比值）→ `metrics.json` 形状与口径数字 → **FID 口径反向断言**（2.95 绑 LSUN-Bedrooms、12.63 绑 COCO、3.60 绑 ImageNet、明确「非 COCO」）→ 复现来源断言（6.0s、非 1.8s、非 LDM/FID 复现）→ 五件套章节完整性。输出 `X passed, Y failed`；全部通过返回 0。

## 复现说明与边界

- **本篇带 `*` 建议复现标记**，但完整复现 LDM（f=4 自编码器 + 1.45B 文生图 + LAION-400M + 178K steps）本机不具备条件。
- **「小型复现」由 `code-tasks/14-diffusion-toy/` 承担**（DDPM 前向加噪 / 单步去噪演示、不训练）：验证扩散内核的可逆性与「必须学 εθ」，34/34 PASS，6.0s；数据为 CIFAR-10 8 张、seed=0。它不是 LDM 训练，也没有复现 FID/IS。
- **目录编号**：按仓库顺序号顺延取 **15**（现有最大为 `14-...`）；这是仓库顺序号，不是手册篇序（手册 [17] 是篇序）。
- **文件不覆盖**：本次归档前目标目录为空；PDF 从 `_sd/` 复制（大小一致 40,842,586 字节），`_extracted.txt` 用 PyMuPDF 重新逐页抽取，五件套与校验脚本为新建。
- **版本**：所有数字以本目录 `sd_2112.10752.pdf`（v2，45 页）为准；附录 A（P16）列出 v2 相对 v1 的更新（文生图换成 1.45B 新模型、类条件重训并改用 CFG 等）。
