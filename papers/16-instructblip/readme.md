# 16-instructblip · 目录清单与说明

> **论文**：Wenliang Dai et al.（9 位作者，†Equal contribution）*InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning*。**arXiv:2305.06500v1 [cs.CV]，2023-05-11；页眉自标「Preprint. Under review.」**
> **任务来源**：手册编号 [4] **泛读**，**第 8 周汇报**，**无配套代码任务**；本目录不含任何复现内容。
> **完成日期**：2026-12-11
> **口径**：泛读篇四部分为「问题 / 方法 / 创新点 / 结果」；全片统一用「小型复现」表述但实际上**本篇无复现内容**，不放训练日志 / 结果图 / 复现代码。

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `泛读笔记.md` | 主笔记：一句话总览 / 论文理解 / 核心方法（指令感知视觉特征提取、Q-Former 以指令为条件、只微调 Q-Former）/ 实验与结果（Table 1–3 逐格标页码列头、Figure 4）/ 创新点 / 局限 / 复盘 / 一句话总结 / 自测题 | ✅ |
| `事实核验表.md` | 逐条数字 → 页码 + 原文摘录 + 核验值 + 是否通过；15 节，含 6 处口径风险与差异清单（以原文为准） | ✅ |
| `术语表.md` | 15 个核心术语速查（术语 + 准确定义 + 白话解释）＋ 近义易混补充 | ✅ |
| `汇报速查卡.md` | 问题 / 方法 / 创新点 / 结果四部分 / 60 秒电梯版 / 10 个必背数字 / 三机制 / 6 个坑 / 接口 / 追问预案 | ✅ |
| `verify_instructblip.py` | 从 `_extracted.txt` 按页反读数字的校验脚本（原文存在性 + 表格逐格 + headline + 四件套完整性 + 口径断言），输出 X passed / Y failed | ✅ |
| `instructblip_2305.06500.pdf` | 原文（arXiv:2305.06500v1，17 页，3,754,058 B ≈ 3.6 MB） | ✅ 已归档 |
| `_extracted.txt` | 原文全文文本抽取（60,708 字节，`===== PAGE N =====` 分页标记，17 页），核数依据 | ✅ |

## 如何核验

1. 在 `papers/16-instructblip/` 下运行：`C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_instructblip.py`
2. 脚本按 `===== PAGE n =====` 切页，逐条断言题名 / 版本 / 摘要 / 方法机制 / Table 1–3 / 数字与口径，并输出通过/失败统计；**全部通过（Y failed = 0）才算封板**。
3. 人工复核入口：`事实核验表.md` 每行的「来源页码 + 原文摘录 + 核验值」，可在 `_extracted.txt` 对应页直接搜到摘录。
4. 口径复核：`事实核验表.md` §14 列出 6 处口径风险（会议二手信息、3B/4B、指标量纲、Figure 4、SOTA 边界、数据集计数），已一律以原文为准；引用题名页 / 版本 / 参数量 / 指标口径 / SOTA 表述前先看该节。

## 关键事实摘要（均已回原文核验）

- **题名 / 版本**：*InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning*，arXiv:2305.06500**v1** [cs.CV]，11 May 2023，「Preprint. Under review.」（P1）。**原文无「NeurIPS 2023」发表信息**（NeurIPS 仅见参考文献条目），用户给的属二手信息，引用须标注。
- **核心思想**：从预训练 BLIP-2（image encoder + Q-Former + LLM）初始化，**只微调 Q-Former，image encoder 与 LLM 冻结**；提出 **instruction-aware visual feature extraction**——指令不只喂 LLM，也喂 Q-Former（经 self-attention 作用于 query），从冻结图像编码器按指令定向提特征（P3、P5）。
- **数据切分**：**26 个数据集 → 13 held-in（指令微调）+ 13 held-out（零样本评测）**；11 任务类别；4 类任务完全 withheld；每任务 10–15 条指令模板（P1、P3、P4）。注：§2.1 写 28、附录 Table 4 列 21，口径不一，按摘要 26 引用。
- **模型四变体**：同一图像编码器 **ViT-g/14**，冻结 LLM 为 **FlanT5-XL(3B) / FlanT5-XXL(11B) / Vicuna-7B / Vicuna-13B**（P6）。**3B 是 LLM，4B 是整模型**（P7），不可混写。
- **训练超参**：60K steps，每 3K 验证，batch 192/128/64，AdamW β1=0.9 β2=0.999 wd=0.05，warmup 1K 步 10⁻⁸→10⁻⁵ + cosine→0，16×A100 40G，2 天（P6）。
- **Table 1（P6）**：13 held-out 零样本。NoCaps(CIDEr)：InstructBLIP **119.9/120.0/123.1/121.9**，BLIP-2 **104.5/98.4/107.5/103.9**，Flamingo-80B **67.2**。**指标混杂**：NoCaps/Flickr30K=CIDEr、HM=AUC、Visdial=MRR、iVQA=accuracy，其余 top-1 accuracy。
- **三个相对提升（P6–P7）**：**15.0%**（FlanT5XL vs BLIP-2 FlanT5XL 平均）、**47.1%**（MSRVTT-QA）、**24.8%**（4B FlanT5XL vs Flamingo-80B 六共享集）。
- **Table 2 消融（P7）**：去掉指令感知，FlanT5XL Held-in Avg. 94.1→89.8、ScienceQA 70.4→63.4；Vicuna-7B iVQA 52.2→36.8（↓15.4）；空间/时序推理掉得最狠。
- **Figure 4（P8）**：同 backbone 同配置下，指令微调与多任务在 held-in 相近，**held-out 指令微调显著更优**，多任务≈BLIP-2——提升来自 instruction tuning 本身。
- **Table 3 下游微调（P8–P9）**：保持 **224×224**、视觉编码器冻结，可训练参数 **1.2B→188M**；4 数据集中 **3 个** SOTA（ScienceQA IMG **90.7%**、OCR-VQA、A-OKVQA），OKVQA 不敌 PaLM-E(562B)。
- **别混的三句话**：① NeurIPS 2023 是二手信息，原文是 arXiv v1 / Preprint. Under review.；② 3B 指 FlanT5-XL LLM，4B 指整模型；③ Table 1 数字不都是 accuracy，且「13 全 SOTA」有个别表格反例。

## 说明与边界

- **本篇为泛读**，手册 [4]，第 8 周汇报，**无配套代码任务**，**不含**复现代码 / `results.md` / `train.log` / 结果图；四部分中「代码理解 / 小型复现」两节改为「方法 / 核心方法」「结果 / 实验与结果」。全片统一用「小型复现」表述，但**明确不出现任何复现内容**。
- **目录编号**：取 **16**（顺延既有编号）；这是仓库顺序号，不是手册篇序（手册 [4] 是篇序）。后续新建目录按实际最大编号顺延，勿倒推重排既有编号。
- **版本**：所有数字以本目录 `instructblip_2305.06500.pdf`（arXiv v1）为准；本地 PDF 17 页（正文 P1–P9、参考文献 P10–P12、附录 A–D P13–P17），未含外部补充材料，附录定性对比（GPT-4 / LLaVA / MiniGPT-4，Figure 5–7）按原文引用，未做外部复核。
- **修改范围**：仅新建 `papers/16-instructblip/` 下的 8 个文件；**未修改其它任何目录**，尤其未运行任何会改写其它目录文件的脚本。
