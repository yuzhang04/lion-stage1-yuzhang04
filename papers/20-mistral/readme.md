# 20-mistral · 目录清单与说明

> **论文**：Albert Q. Jiang et al.（18 位作者，Mistral AI）*Mistral 7B*。**arXiv:2310.06825v1 [cs.CL]，2023-10-10；Apache 2.0 license**。
> **任务来源**：手册编号 **[9]**，W6 本周**泛读**（无 `*` 复现标记，无配套代码任务）；同周精读 VPT[8]* 由另一子代理负责，**本目录不涉及 18-vpt**；按仓库顺延取目录编号 `20-mistral`。
> **完成日期**：2026-12-12
> **口径**：泛读篇四部分为「问题 / 方法 / 创新点 / 结果」；全片统一用「小型复现」表述，Mistral 7B 本身无复现内容。本周**无代码任务**，不放训练日志与结果图。
> **铁律执行**：所有数字从原文 `_extracted.txt`（含 `===== PAGE N =====` 页标记）逐页反读，pypdf 核对 PDF 首页；与用户线索不符处一律以原文为准（共 6 处，见 `事实核验表.md` §13）。

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `泛读笔记.md` | 主笔记：一句话总览 / 论文理解 / 核心方法与架构（GQA·SWA·rolling cache）/ 实验与结果（Table 1–5 逐格标页码）/ 创新点 / 局限 / 与用户线索 6 处差异 / 自测卡 / 产出索引 | ✅ |
| `事实核验表.md` | 逐条数字 → 页码 + 原文摘录 + 核验值 + 是否通过；14 节，含用户线索 6 处差异（以原文为准）、原文未出现术语标注、跨表回算 | ✅ |
| `术语表.md` | 16 个核心术语速查（术语 + 准确定义 + 白话解释）＋ 近义易混补充；含「原文未出现」标注 | ✅ |
| `汇报速查卡.md` | 问题 / 方法 / 创新点 / 结果四部分 / 60 秒电梯版 / 10 个必背数字 / 三机制 / 8 个坑 / 追问预案（泛读无复现） | ✅ |
| `verify_mistral.py` | 从 `_extracted.txt` 按页反读数字的校验脚本（原文存在性 + 表格逐格 + headline + 五件产物完整性 + 口径断言 + 反向断言） | ✅ |
| `mistral_2310.06825.pdf` | 原文（arXiv:2310.06825v1，9 页，3,749,788 B ≈ 3.6 MB，pypdf 实读 9 页） | ✅ 已归档 |
| `_extracted.txt` | 原文全文文本抽取（25,628 字符，`===== PAGE n =====` 分页标记，9 页），核数依据 | ✅ |

## 如何核验

1. 在 `papers/20-mistral/` 下运行：`C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_mistral.py`
2. 脚本按 `===== PAGE n =====` 切页，逐条断言题名 / 版本 / 摘要 / 架构参数 / Table 1–5 / 数字与口径，并输出 `X passed / Y failed` 统计；**全部通过且返回 0 才算封板**。
3. 人工复核入口：`事实核验表.md` 每行的「来源页码 + 原文摘录 + 核验值」，可在 `_extracted.txt` 对应页直接搜到摘录。
4. 线索差异复核：`事实核验表.md` §13 列出 6 处用户线索与原文不符或需精确化之处，一律以原文为准；引用 32K / 34B / MoE / MT-Bench 措辞 / NQ 例外前先看该节。

## 关键事实摘要（均已回原文核验）

- **题名 / 版本**：*Mistral 7B*，arXiv:2310.06825**v1** [cs.CL]，**10 Oct 2023**，**Apache 2.0**，18 位作者，9 页（P1）。无会议 / Best Paper 字样，按预印本引用。
- **架构（Table 1，P2）**：dim **4096** / **32 层** / head_dim 128 / hidden_dim 14336 / **n_heads 32** / **n_kv_heads 8** / **window_size 4096** / **context_len 8192** / vocab 32000。
- **GQA**：32 query 头 / 8 KV 头（每 4 个 query 共享 1 个 KV）；降解码显存、允许更大 batch size、提吞吐（P1–P2）。
- **SWA + 层间 rolling**：窗口 W=**4096**，32 层累计理论跨度 **≈131K**（不是 32K）；16K 序列上比 vanilla 快 **2×**（P2）。
- **Rolling cache / pre-fill**：cache 固定 W、位置 i 存 `i mod W`，**32K 序列省 8× 显存**（P2）；长 prompt 用 window 作 chunk size 切块预填（P3）。
- **Table 2（P4）**：Mistral 7B MMLU **60.1** / HellaSwag 81.3 / WinoG 75.3 / PIQA 83.0 / Arc-e 80.0 / Arc-c 55.5 / **NQ 28.8（唯一未超 13B，13B 为 29.0）** / TriviaQA 69.9 / HumanEval **30.5** / MBPP **47.5** / MATH **13.1** / GSM8K **52.2**。12 项中 11 项超 Llama 2 13B。
- **等效规模（P4）**：推理/理解/STEM 上约 **>3×** 的 Llama 2；知识类压缩率 **1.9×**（参数量限制知识存储）。
- **34B 身份**：**Llama 1 34B**（Llama 2 34B 未开源，P3 脚注 4），在数学/代码/推理上「大幅超越」而非「接近」。
- **Instruct（P4 Table 3）**：MT-Bench **6.84±0.07** > Llama 2 13B-Chat **6.65**（+0.19），Arena **1031**>1012；人评 **5020 vs 4143**（截至 2023-10-06）。但 WizardLM 13B 7.2 更高，原文只说「与 13B-Chat 可比」。
- **护栏（P5–P6）**：system prompt 下 MT-Bench 6.84→6.58（Mistral prompt）/6.38（Llama 2 prompt）；175 unsafe prompts 上 100% 拒绝；self-reflection precision **99.4%** / recall **95.6%**。
- **别混的几句话**：① 有效感受野约 **131K**、context_len **8192**、**32K 是显存测试长度**；② 34B 是 **Llama 1** 不是 Llama 2；③ 原文**无** MoE/8×7B；④ 原文**无** RoPE/SwiGLU/RMSNorm/量化/Mixed Batch；⑤ MT-Bench 赢 Llama 2 13B-Chat ≠ 赢所有 13B。

## 说明与边界

- **本篇为泛读**，手册 [9] 无 `*` 复现标记，**不含**复现代码 / `results.md` / `train.log` / 结果图；按 W6 汇报约定，四部分中「代码理解 / 小型复现」两节改为「方法 / 核心方法与架构」「结果 / 实验设置与结果」。本周**无代码任务**。
- **目录编号**：按仓库顺延取 **20**（现有最大为 `19-flamingo`）；这是仓库顺序号，不是手册篇序（手册 [9] 是篇序）。后续新建目录按实际最大编号顺延，勿倒推重排既有编号。
- **版本**：所有数字以本目录 `mistral_2310.06825.pdf`（arXiv v1）为准；本地 PDF 9 页（正文 + 参考文献），未含 appendix，文中 Figure 1–6 均按原文引用。
- **修改范围**：仅新建 `papers/20-mistral/` 下的 6 个文件；**未修改** PDF、`_extracted.txt` 或仓库其他任何目录/文件。
