# 14-llava · 目录清单与说明

> **论文**：Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning*. University of Wisconsin–Madison / Microsoft Research / Columbia University. **arXiv:2304.08485v2 [cs.CV]**（2023-12-11；本地 PDF 页眉自标此版本）；**NeurIPS 2023**（P1 页脚；「Oral」为二手信息，PDF 未写）
> **任务来源**：精读 LLaVA[14]\*（带 `*` 为建议复现标记），按仓库顺延取目录编号 `14-llava`；小型复现 `code-tasks/13-llava-proj/`
> **任务类型**：精读（手册 [14]，**带 `*` 建议复现标记**）
> **排期**：`学习计划_v6_修订版` W5（2026/12/07–12/13），第 8 周汇报；本周小型复现 `code-tasks/13-llava-proj/`（冻结双塔投影层对齐实验），**已跑通（top-1 0.1032→0.3245（+22.12pt），33.0 s，InfoNCE≠论文 LM loss）**。本次按用户指令于 **2026-12-11** 完成归档
> **完成日期**：2026-12-11

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `精读笔记.md` | 主笔记：元信息 / 五段式对应 / 论文理解 / 核心方法与架构（Eq.1 + 两阶段 + GPT-4 造数据）/ 实验与结果（Table 3–8 逐表带页码）/ 创新点 / 局限 / 代码理解与小型复现 / 复盘 / 一句话总结 / 自测卡 20 题（31 KB） | ✅ |
| `事实核验表.md` | 逐数字 → 原文页码 + 原文摘录 + 核验值 + 是否通过；12 节，含题名页/摘要 headline/方法/表格/小型复现，3 处口径风险 + 4 处来源澄清 + 12 组回算 | ✅ |
| `术语表.md` | 17 个核心术语（LLaVA / 视觉指令 / 投影 W / Eq.1 / CLIP ViT-L/14 / 两阶段 / GPT-4 造数据 / 158K / InfoNCE 等）＋ 近义易混补充 | ✅ |
| `汇报速查卡.md` | 60 秒电梯版 / 问题·方法·创新点·结果四部分 / 14 个必背数字 / 小型复现一句话口径 / 6 个坑 / 接口 / 追问预案 | ✅ |
| `verify_llava.py` | 从 `_extracted.txt` 按页反读数字 + 8 文件存在性 + 关键数字/口径断言的校验脚本 | ✅ |
| `llava_2304.08485.pdf` | 原文（arXiv:2304.08485v2，25 页，5,906,135 字节） | ✅ 已归档 |
| `_extracted.txt` | 原文全文文本抽取（88,080 字符，分页标记 `===== PAGE N =====`），核数依据 | ✅ |
| （小型复现）`../../code-tasks/13-llava-proj/` | W5 冻结双塔投影层对齐实验：0.1032→0.3245（+22.12pt），33.0 s，InfoNCE≠论文 LM loss 已明示 | ✅ |

## 关键数字速查（均已回原文核验）

- **题目/版本**：Visual Instruction Tuning；**arXiv:2304.08485v2 [cs.CV], 11 Dec 2023**；NeurIPS 2023（P1）。4 位作者，前两位共同一作。
- **摘要 headline**：相对 GPT-4 **85.1%**（合成多模态指令数据集）；ScienceQA **92.53%**（LLaVA+GPT-4 协同，P1）。
- **数据（P3–P4）**：captions + bounding boxes 符号化 COCO 图像 → 纯文本 GPT-4 造 **158K** 指令数据 = **58K 对话 + 23K 详细描述 + 77K 复杂推理**；仅少量人工种子样例。
- **架构（P4）**：**Eq.1 `Hv = W·Zv, Zv = g(Xv)`**，一层可训练线性 W；视觉编码器 **CLIP ViT-L/14**（倒数第二层特征更好）；LLM **Vicuna**，`<STOP> = ###`。
- **两阶段（P5、P20）**：Stage1 冻结视觉塔+LLM，θ=W，CC-**595K**，1 ep，lr **2e-3**，batch **128**；Stage2 冻结视觉塔，θ={W,φ}，158K，3 ep，lr **2e-5**，batch **32**；8×A100，<4h + <10h。
- **LLaVA-Bench（P7）**：COCO 30 图/90 题，Full data 相对分 **85.1%**（All）；In-the-Wild 24 图/60 题，LLaVA **67.3%**（All）/ **81.7%**（复杂推理），比 BLIP-2 +29%、OpenFlamingo +48%。
- **ScienceQA（P8–P9）**：21k 题（3 subjects/26 topics/127 categories/379 skills）；LLaVA 单模型 **90.92%**（reason-first、12ep）；GPT-4 2-shot **82.69%**；complement **90.97%**；**judge 集成 92.53% 新 SoTA**。
- **消融（P9 Table 8）**：最后层特征 -0.96、answer-first -1.15、from scratch -5.11、7B -1.08。
- **小型复现（13-llava-proj）**：i2t top-1 **0.1032→0.3245（+22.12pt）**；每 epoch 0.2476→0.3075→0.3245；InfoNCE loss 2.7812→2.0187→1.9527；**33.0 s**；仅 W+logit_scale 可训。

## 三条必须带上的口径（与 `事实核验表.md` §11 对应）

1. **85.1% 是相对分**：LLaVA-Bench(COCO) 全量数据 All 栏相对 GPT-4 的相对分，不是绝对准确率；In-the-Wild 的 67.3% 是另一个基准。
2. **92.53% 是集成**：LLaVA+GPT-4(judge) 的 ScienceQA 结果；LLaVA 单模型是 90.92%。且 158K 指令样本 ≠ P6 的 ~80K 唯一图像。
3. **小型复现口径**：**33.0 s**（metrics/log）为准，results.md 的 15.9 s 是旧值；**InfoNCE ≠ 论文 LM loss（Eq.3）**、随机塔非真实 CLIP/Vicuna；4096 维（Vicuna-7B 模型卡）与「256 token/224px」（ViT-L/14 派生推断）均非论文原文数字。**非论文指标复现。**

> 另有来源澄清：arXiv 为 **v2 / 11 Dec 2023**；P1 页脚写 NeurIPS 2023 但**全文未出现 "Oral"**（二手信息）；详见 `事实核验表.md` §11。

## 如何核验

在本目录运行：

```bash
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_llava.py
```

脚本会逐条检查：8 个文件存在且非空 → PDF 大小与 25 页 `===== PAGE N =====` 标记 → P1 题名/作者/版本/摘要 headline → P3–P4 数据生成与 Eq.1 架构 → P5/P20 两阶段配置 → P7–P9 各表逐格数字 → headline 回算（58+23+77=158、82.69−75.17=7.52、90.92−85.81=5.11 等）→ `metrics.json` 复现数字与口径断言（0.1032/0.3245/+22.12/33.0、InfoNCE≠LM loss）→ 五件套章节完整性。输出 `X passed, Y failed`；全部通过返回 0。

## 复现说明与边界

- **本篇带 `*` 建议复现标记**，但完整复现需真实 CLIP ViT-L/14 + Vicuna 权重与 **8×A100**（Stage1 <4h + Stage2 <10h，P20），本机不具备条件。
- **「小型复现」由 `code-tasks/13-llava-proj/` 承担**（冻结双塔投影层对齐实验、不加载真实权重）：验证「一层 W 能把冻结视觉特征对齐到冻结词空间」，top-1 0.1032→0.3245（+22.12pt），耗时 33.0 s。损失用 InfoNCE（计划口径）、视觉塔/词空间随机模拟，**不是论文指标复现**。
- **目录编号**：按仓库顺序号顺延取 **14**（现有最大为 `13-seem`）；这是仓库顺序号，不是手册篇序。
- **文件不覆盖**：本次归档前目标目录为空；PDF 从工作副本复制（同一文件），`_extracted.txt` 用 PyMuPDF 按页重抽（每页 `===== PAGE N =====`），其余为新建。
- **版本**：所有数字以本目录 `llava_2304.08485.pdf`（v2）为准。
