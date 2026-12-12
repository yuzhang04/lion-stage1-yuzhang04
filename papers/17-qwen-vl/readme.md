# 17-qwen-vl · 目录清单与说明

> **论文**：Jinze Bai et al.（9 位作者，∗Equal contribution / †Corresponding author）*Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*（模型名 **Qwen-VL**）。**arXiv:2308.12966v3 [cs.CV]，2023-10-13**；Alibaba Group。
> **任务来源**：手册编号 **[2]** 泛读，**第 8 周汇报**（按本次任务给定口径），**无 `*` 复现标记、无配套代码任务**。口径提醒：本地 v6 计划表把 Qwen-VL[2] 列在 W5、v4/v5 列 W6，与本次「第 8 周」不一致，周次以本次任务为准（`事实核验表.md` §13-⑤）。
> **完成日期**：2026-12-11
> **口径**：泛读篇四部分为「问题 / 方法 / 创新点 / 结果」；全片统一用「小型复现」表述，Qwen-VL 本身无复现内容。

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `泛读笔记.md` | 主笔记：一句话定位 / 论文理解 / 核心方法（三阶段 / 448 / 位置感知适配器 / 理解+定位+文字读取统一）/ 实验与结果（Table 4–7、消融）/ 创新点 / 局限 / 复盘 / 一句话总结 / 自测题 | ✅ |
| `事实核验表.md` | 逐条数字 → 页码 + 原文摘录 + 核验值 + 是否通过；14 节，含用户线索 4 处差异、3 处口径风险（题名 v1/v3、1.4B vs 1.5B、Table 7 子列归属）、回算一致性 | ✅ |
| `术语表.md` | 14 个核心术语速查（术语 + 准确定义 + 白话解释）＋ 近义易混补充 | ✅ |
| `汇报速查卡.md` | 问题 / 方法 / 创新点 / 结果四部分 / 60 秒电梯版 / 10 个必背数字 / 三机制 / 8 个坑 / 接口 / 追问预案 | ✅ |
| `verify_qwen_vl.py` | 从 `_extracted.txt` 按 `===== PAGE N =====` 反读数字的校验脚本（8 文件存在性 + 关键数字 + 题名 v3 断言 + 口径断言） | ✅ |
| `qwen_2308.12966.pdf` | 原文（arXiv:2308.12966v3，24 页，6,329,953 B ≈ 6.0 MB） | ✅ 已归档 |
| `_extracted.txt` | 原文全文文本抽取（60,697 字符，`===== PAGE N =====` 分页标记，PyMuPDF 按页抽取，24 页），核数依据 | ✅ |

## 如何核验

1. 在 `papers/17-qwen-vl/` 下运行：`C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_qwen_vl.py`
2. 脚本按 `===== PAGE N =====` 切页，逐条断言题名 / 版本 / 摘要 / 架构 / 三阶段 / Table 1–11 关键数字 / 口径反向断言，并输出 `X passed / Y failed`；**全部通过、返回 0 才算封板**。
3. 人工复核入口：`事实核验表.md` 每行的「来源页码 + 原文摘录 + 核验值」，可在 `_extracted.txt` 对应页直接搜到摘录。
4. 线索差异复核：`事实核验表.md` §13 列出 4 处用户线索与原文不符/需标注之处（7.7B vs 9.6B、Q-Former 术语、224→448 阶段、题名 v1/v3），已一律以原文 / 本次任务口径为准。

## 关键数字速查（均已回原文核验）

- **题名 / 版本**：*Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*，arXiv:2308.12966**v3** [cs.CV]，**13 Oct 2023**，9 位作者，Alibaba Group（P1）。**全文无会议 / Best Paper 字样**。
- **参数（Table 1，P4）**：Vision Encoder **1.9B** + VL Adapter **0.08B** + LLM **7.7B** = **Total 9.6B**；底座 **Qwen-7B**，且是 *intermediate checkpoint*（P23）。**7.7B 不是总参数**。
- **架构（P3–P4）**：视觉编码器 OpenCLIP **ViT-bigG**，patch stride **14**；适配器 **Position-aware Vision-Language Adapter**（**不是 Q-Former**），单层 cross-attention、**256** 可学习 query、**2D 绝对位置编码**，压缩到 256 长。
- **三阶段（P5–P6、Table 8 P20）**：① **50,000** steps / **224×224** / 冻结 LLM；② **19k** steps / 升 **448×448** / 解冻全模型 / 7 任务；③ **8k** steps / 350k 指令 / 冻结 ViT → Qwen-VL-Chat。
- **数据（P5–P6）**：阶段① **5B → 1.4B**（28% 保留），英 **77.3%** / 中 **22.7%**，消耗约 **1.5B** 样本 / **500B** tokens；阶段② OCR **24.8M** 最大，其他 19.7M / 3.6M / 3.5M / 8.7M / 8.7M / 7.8M。
- **接口（P4）**：`<img>`/`</img>`；框归一化 **[0,1000)**，`"(Xtl,Ytl),(Xbr,Ybr)"` 当文本 token，`<box>`/`</box>`、`<ref>`/`</ref>`，无需额外位置词表。
- **结果（P7–P9）**：Flickr30K CIDEr **85.8**（SOTA）、VQAv2 **79.5**、OKVQA **58.6**、GQA **59.3**；TextVQA **63.8**、DocVQA **65.1**；RefCOCO val **89.36** / test-A **92.26**、GRIT **78.22**；Qwen-VL-Chat TouchStone En **645.2** / Cn **401.2**、MME **1487.58 / 360.71**。
- **消融（P22–P23）**：448 全局 **10s/iter** vs 896 全局 **60s/iter**，最终用 448 + global attention；纯文本 Qwen-VL MMLU **50.7**（中间 Qwen-7B 49.9、最终 58.2）。
- **别混的三句话**：① 总参数是 9.6B，7.7B 只是 LLM；② 适配器不叫 Q-Former（那是 BLIP-2）；③ 224→448 发生在第二阶段，不是全程 448。

## 说明与边界

- **本篇为泛读**，手册 [2] 无 `*` 复现标记、**无配套代码任务**，不含复现代码 / `results.md` / `train.log` / 结果图；汇报四部分为「问题 / 方法 / 创新点 / 结果」。
- **题名口径（重点）**：PDF 首页正式题名是 v3 的 *A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*（P1）。**v1 旧题** *Qwen-VL: A Frontier Large Vision-Language Model with Versatile Abilities* 来自 arXiv v1 题名页（联网核对，2026-12-11），本地 v3 PDF 全文不含该字符串，**仅作手册旧题口径标注**，不参与论文数字口径。引用一律以 v3 PDF 首页为准。
- **版本**：所有数字以本目录 `qwen_2308.12966.pdf`（arXiv v3）为准；本地 PDF 24 页（正文 + 参考文献 + 附录 A–E），v1/v2 题名与日期来自 arXiv 提交历史，不在本地 PDF 内。
- **目录编号**：按仓库顺延取 **17**（现有最大为 `16-instructblip`）；这是仓库顺序号，不是手册篇序（手册 [2] 是篇序）。
- **修改范围**：仅新建 `papers/17-qwen-vl/`；未修改 `papers/13-seem/` 或仓库其他任何文件，未运行会改写其它目录的脚本。
