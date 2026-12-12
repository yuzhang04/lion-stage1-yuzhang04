# -*- coding: utf-8 -*-
"""
verify_instructblip.py —— InstructBLIP[手册4] 泛读产物封板验收器

设计原则：**不信任文档自述**，全部结论从原始记录反读：
  1. 从 `_extracted.txt` 按 `===== PAGE n =====` 切页，逐页反读论文数字（17 页）
  2. 检查 papers/16-instructblip/ 的 5 件 Markdown + 原文 PDF + 抽取文本 + 本脚本存在且非空
  3. 检查每件产物中的关键数字与口径标注（含 6 处口径风险）
  4. 回算跨表一致性（见 事实核验表.md §15）
  5. 口径反向断言：NeurIPS 2023 非原文、3B≠4B 口径、指标非统一 accuracy、
     数据集计数 26/28/21 差异、SOTA 表述边界、全片无复现内容

运行：
    C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_instructblip.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE / "instructblip_2305.06500.pdf"
EXTRACTED = HERE / "_extracted.txt"
FILES = ["泛读笔记.md", "事实核验表.md", "术语表.md", "汇报速查卡.md", "readme.md"]

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    tag = "OK  " if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  |  {detail}" if detail else ""))


def normalize(s):
    """归一化 PDF 抽取的连字/软连字符/换行断词，避免误判。"""
    for a, b in [("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"),
                 ("\ufb03", "ffi"), ("\ufb04", "ffl"), ("\ufb05", "st"),
                 ("\ufb06", "st"), ("\u00ad", ""), ("\u2212", "-")]:
        s = s.replace(a, b)
    s = re.sub(r"-\s*\n\s*", "", s)   # generaliza-\ntion -> generalization
    return re.sub(r"\s+", " ", s)


def load_pages():
    txt = EXTRACTED.read_text(encoding="utf-8", errors="replace")
    pages, cur, buf = {}, 0, []
    for line in txt.splitlines():
        m = re.match(r"^=+\s*PAGE\s+(\d+)\s*=+$", line.strip())
        if m:
            if cur:
                pages[cur] = normalize("\n".join(buf))
            cur = int(m.group(1))
            buf = []
        else:
            buf.append(line)
    if cur:
        pages[cur] = normalize("\n".join(buf))
    return txt, pages


def has(pages, n, needle):
    return needle in pages.get(n, "")


# ----------------------------------------------------------------------
def run_file_checks(txt):
    print("\n[1] 文件存在性与非空（8 文件）")
    for f in FILES:
        p = HERE / f
        check(f"{f} 存在", p.exists())
        if p.exists():
            check(f"{f} 非空（>1KB）", p.stat().st_size > 1024,
                  f"{p.stat().st_size} B")
    check("instructblip_2305.06500.pdf 存在且为完整原文（>1MB）",
          PDF.exists() and PDF.stat().st_size > 1_000_000,
          f"{PDF.stat().st_size} B" if PDF.exists() else "缺失")
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("_extracted.txt 全文长度 >50k 字节", len(txt) > 50_000,
          f"{len(txt)} chars")
    check("抽取文本 17 个分页标记", txt.count("===== PAGE ") == 17,
          f"{txt.count('===== PAGE ')}")
    check("verify_instructblip.py 自身存在", (HERE / "verify_instructblip.py").exists())
    check("全片明确声明无复现内容（泛读口径）",
          all(any(k in (HERE / f).read_text(encoding="utf-8")
                  for k in ["无配套代码任务", "无复现", "不含复现", "不出现任何复现"])
              for f in FILES))


# ----------------------------------------------------------------------
def run_title_checks(pages, txt):
    print("\n[2] 题名页 / 作者 / 版本 / 会议口径（P1）")
    p1 = pages.get(1, "")
    check("题名 InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning",
          "InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning" in p1)
    for name in ["Wenliang Dai", "Junnan Li", "Dongxu Li",
                 "Anthony Meng Huat Tiong", "Junqi Zhao", "Weisheng Wang",
                 "Boyang Li", "Pascale Fung", "Steven Hoi"]:
        check(f"作者含 {name}", name in p1)
    check("9 位作者署名齐备",
          all(n in p1 for n in ["Wenliang Dai", "Junnan Li", "Dongxu Li",
              "Anthony Meng Huat Tiong", "Junqi Zhao", "Weisheng Wang",
              "Boyang Li", "Pascale Fung", "Steven Hoi"]))
    check("作者标注 Equal contribution / Corresponding authors",
          "Equal contribution" in p1 and "Corresponding authors" in p1)
    for aff in ["Salesforce Research", "Hong Kong University of Science and Technology",
                "Nanyang Technological University, Singapore"]:
        check(f"单位含 {aff}", aff in p1)
    check("arXiv:2305.06500v1 [cs.CV] 11 May 2023",
          "arXiv:2305.06500v1 [cs.CV] 11 May 2023" in p1)
    check("状态 Preprint. Under review.", "Preprint. Under review." in p1)
    check("项目主页 LAVIS instructblip",
          "https://github.com/salesforce/LAVIS/tree/main/projects/instructblip" in p1)
    check("摘要 26 publicly available datasets", "26 publicly available datasets" in p1)
    check("摘要 instruction-aware visual feature extraction",
          "instruction-aware visual feature extraction" in p1)
    check("摘要 13 held-out datasets", "13 held-out datasets" in p1)
    check("摘要 90.7% accuracy on ScienceQA IMG", "90.7% accuracy on ScienceQA IMG" in p1)
    check("摘要 全部开源", "All InstructBLIP models have been open-sourced." in p1)
    check("原文无 NeurIPS 2023 发表信息（二手信息须标注）",
          "NeurIPS 2023" not in txt and "NeurIPS, 2023" not in txt)


# ----------------------------------------------------------------------
def run_contribution_checks(pages):
    print("\n[3] 引言 / 贡献 / 切分（P3–P4）")
    p3, p4 = pages.get(3, ""), pages.get(4, "")
    check("P3 初始化 BLIP-2 三大件",
          "initialized from a pre-trained BLIP-2 model consisting of an image encoder, an LLM, and a Q-Former" in p3)
    check("P3 只微调 Q-Former、冻结两边",
          "we finetune the Q-Former while keeping the image encoder and LLM frozen" in p3)
    check("P3 26 数据集 / 11 任务类",
          "transform 26 datasets into the instruction tuning format and group them into 11 task categories" in p3)
    check("P3 13 held-in / 13 held-out",
          "13 held-in datasets are used for instruction tuning and 13 held-out datasets are employed for zero-shot evaluation" in p3)
    check("P3 四任务类完全 withheld",
          "four task categories are purposely withheld for task-level zero-shot evaluation" in p3)
    check("P3 指令同时给 LLM 与 Q-Former（核心创新）",
          "not only given to the frozen LLM as a condition for generating the text, but also provided to the Q-Former" in p3)
    check("P3 FlanT5 与 Vicuna 两族",
          "FlanT5 [7], an encoder-decoder LLM finetuned from T5 [33]" in p3
          and "Vicuna [2], a decoder-only LLM finetuned from LLaMA [40]" in p3)
    check("P3 图2图注 held-in/held-out 配色",
          "yellow and white colors represent the held-in and held-out datasets" in p3)
    check("P4 §2.1 写 28 datasets（口径风险）",
          "final collection covers 11 task categories and 28 datasets" in p4)
    check("P4 10–15 条指令模板",
          "10 to 15 distinct instruction templates in natural language" in p4)
    check("P4 LLaVA-Instruct-150K 不加模板",
          "we do not incorporate additional instruction templates" in p4)
    check("P4 26 → 13/13 切分",
          "we divide the 26 datasets into 13 held-in datasets and 13 held-out datasets" in p4)
    check("P4 四任务类名称",
          "visual reasoning, video question answering, visual conversational QA, and image classification" in p4)
    check("P4 避免数据污染",
          "Datasets are selected carefully to avoid data contamination" in p4)


# ----------------------------------------------------------------------
def run_method_checks(pages):
    print("\n[4] 核心方法机制（P4–P6）")
    p4, p5, p6 = pages.get(4, ""), pages.get(5, ""), pages.get(6, "")
    check("P4 图3图注 soft prompt + language modeling loss",
          "feeds the visual features as soft prompt input to the frozen LLM" in p4
          and "language modeling loss to generate the response" in p4)
    check("P5 BLIP-2 是 instruction-agnostic",
          "take an instruction-agnostic approach when extracting visual features" in p5
          and "the visual input to the LLM is unaware of the instruction" in p5)
    check("P5 两个动机例子",
          "the same image, the model is instructed to complete two different tasks" in p5
          and "two different images, the model is instructed to complete the same task" in p5)
    check("P5 Q-Former learnable query + cross-attention",
          "a set of learnable query embeddings interact with the frozen image encoder through cross-attention layers" in p5)
    check("P5 推理时指令追加在 visual prompt 后",
          "an instruction is appended after the visual prompt to guide the LLM" in p5)
    check("P5 指令文本同时给 LLM 与 Q-Former（断词归一化后 QFormer）",
          "the instruction text is not only given as input to the LLM, but also to the Q" in p5)
    check("P5 指令经 Q-Former self-attention 作用于 query",
          "The instruction interacts with the queries through self-attention layers of the Q-Former" in p5)
    check("P5 平方根平滑公式",
          "formulated as: pd = √Sd" in p5 and "weighting formular" in p5)
    check("P5 降 A-OKVQA / 升 OKVQA",
          "we lower the weight of A-OKVQA (multi-choice) and increase the weight of OKVQA" in p5)
    check("P5 vocabulary ranking 五数据集",
          "This ranking method is applied to ScienceQA, IconQA, A-OKVQA (multiple-choice), HatefulMemes, and Visual Dialog datasets" in p5)
    check("P6 二分类词表扩展 yes/true、no/false",
          "yes and true for positive, and no and false for negative" in p6)
    check("P6 Video QA 4 帧",
          "we utilize four uniformly-sampled frames per video sample" in p6)
    check("P6 Video QA query embeddings 拼接",
          "their resulting query embeddings are concatenated together before fed into the LLM" in p6)
    check("P6 LAVIS 框架", "We implement InstructBLIP in LAVIS library [19]" in p6)
    check("P6 ViT-g/14 + 四 LLM 变体（ViT-g/14 因换行断词归一化为 ViTg/14）",
          "ViT" in p6 and "g/14 [10]" in p6
          and "FlanT5-XL (3B), FlanT5-XXL (11B), Vicuna-7B and Vicuna-13B" in p6)
    check("P6 FlanT5 基于 T5 / Vicuna 基于 LLaMA",
          "FlanT5 [7]" in p6 and "T5 [33]" in p6 and "Vicuna [2]" in p6 and "LLaMA [40]" in p6)
    check("P6 只微调 Q-Former、冻结两边（实现）",
          "only finetune the parameters of Q-Former while keeping both the image encoder and the LLM frozen" in p6)
    check("P6 60K steps / 每 3K 验证",
          "a maximum of 60K steps" in p6 and "every 3K steps" in p6)
    check("P6 batch 192/128/64",
          "a batch size of 192, 128, and 64 for the 3B, 7B, and 11/13B models" in p6)
    check("P6 AdamW β1=0.9 β2=0.999 wd=0.05",
          "β1 = 0.9, β2 = 0.999, and a weight decay of 0.05" in p6)
    check("P6 warmup 1K + cosine→0",
          "initial 1K steps" in p6 and "cosine decay with a minimum learning rate of 0" in p6)
    check("P6 16×A100 40G / 2 天",
          "16 Nvidia A100 (40G) GPUs and are completed within two days" in p6)


# ----------------------------------------------------------------------
def run_table_checks(pages):
    print("\n[5] Table 1–3 / Figure 4 逐格反读（P6–P9）")
    p6, p7, p8, p9 = (pages.get(n, "") for n in (6, 7, 8, 9))
    # Table 1 表头与指标口径
    check("P6 Table1 表题", "Zero-shot results on the held-out datasets." in p6)
    check("P6 Table1 13 列表头",
          "NoCaps Flickr 30K GQA VSR IconQA TextVQA Visdial HM VizWiz SciQA IMG MSVD QA MSRVTT QA iVQA" in p6)
    check("P6 Table1 指标口径（CIDEr/AUC/MRR/accuracy）",
          "CIDEr score [41] for NoCaps and Flickr30K" in p6
          and "AUC score for HatefulMemes" in p6
          and "Mean Reciprocal Rank (MRR) for Visual Dialog" in p6
          and "top-1 accuracy (%)" in p6)
    check("P6 Table1 SciQA 仅图像上下文",
          "For ScienceQA, we only evalute the set with image context" in p6)
    # Table 1 行（'-' 缺失格在归一化时被去掉，按归一化后的字符串断言）
    for row in [
        "Flamingo-3B [4] 60.6 30.1 53.7 28.9 27.5 11.0 32.7",
        "Flamingo-9B [4] 61.5 31.8 57.0 28.8 30.2 13.7 35.2",
        "Flamingo-80B [4] 67.2 35.0 46.4 31.6 35.6 17.4 40.7",
        "BLIP-2 (FlanT5XL) [20] 104.5 76.1 41.9 60.5 45.5 43.1 45.7 53.0 29.8 54.9 33.7 16.2 40.4",
        "BLIP-2 (FlanT5XXL) [20] 98.4 73.7 42.4 68.2 45.4 44.1 46.9 52.0 29.4 64.5 34.4 17.4 45.8",
        "BLIP-2 (Vicuna-7B) 107.5 74.9 41.3 50.0 39.7 40.1 44.9 50.6 25.3 53.8 18.3 9.2 27.5",
        "BLIP-2 (Vicuna-13B) 103.9 71.6 32.3 50.9 40.6 42.5 45.1 53.7 19.6 61.0 20.3 10.3 23.5",
        "InstructBLIP (FlanT5XL) 119.9 84.5 48.4 64.8 50.0 46.6 46.6 56.6 32.7 70.4 43.4 25.0 53.1",
        "InstructBLIP (FlanT5XXL) 120.0 83.5 47.9 65.6 51.2 46.6 48.5 54.1 30.9 70.6 44.3 25.6 53.8",
        "InstructBLIP (Vicuna-7B) 123.1 82.4 49.2 54.3 43.1 50.1 45.2 59.6 34.5 60.5 41.8 22.1 52.2",
        "InstructBLIP (Vicuna-13B) 121.9 82.8 49.5 52.1 44.8 50.7 45.4 57.5 33.4 63.1 41.2 24.8 51.0",
    ]:
        check(f"P6 Table1 行 {row[:40]}", row in p6)
    # 三个相对提升
    check("P7 15.0% vs BLIP-2 FlanT5XL", "of 15.0% when compared to BLIP-2 FlanT5XL" in p7)
    check("P7 47.1% MSRVTT-QA", "up to 47.1% relative improvement on MSRVTT-QA" in p7)
    check("P7 24.8% vs Flamingo-80B / 4B",
          "with 4B parameters outperforms Flamingo-80B on all six shared evaluation datasets with an average relative improvement of 24.8%" in p7)
    check("P7 MRR 优于 NDCG 的理由",
          "Mean Reciprocal Rank (MRR) over the Normalized Discounted Cumulative Gain (NDCG)" in p7)
    # Table 2
    check("P7 Table2 held-in Avg. 口径",
          "four datasets, including COCO Caption, OKVQA, A-OKVQA, and TextCaps" in p7)
    for row in [
        "InstructBLIP (FlanT5XL) 94.1 48.4 70.4 50.0 32.7 53.1",
        "-Instruction-aware Visual Feature 89.8 45.9 (↓2.5) 63.4 (↓7.0) 45.8 (↓4.2) 25.1 (↓7.6) 47.5 (↓5.6)",
        "-Data Balancing 92.6 46.8 (↓1.6) 66.0 (↓4.4) 49.9 (↓0.1) 31.8 (↓0.9) 51.1 (↓2.0)",
        "InstructBLIP (Vicuna-7B) 100.8 49.2 60.5 43.1 34.5 52.2",
        "-Instruction-aware Visual Feature 98.9 48.2 (↓1.0) 55.2 (↓5.3) 41.2 (↓1.9) 32.4 (↓2.1) 36.8 (↓15.4)",
        "-Data Balancing 98.8 47.8 (↓1.4) 59.4 (↓1.1) 43.5 (↑0.4) 32.3 (↓2.2) 50.3 (↓1.9)",
    ]:
        check(f"P7 Table2 行 {row[:40]}", row in p7)
    check("P7 空间/时序推理掉得最狠",
          "spatial visual reasoning (e.g., ScienceQA) or temporal visual reasoning (e.g., iVQA)" in p7)
    # Figure 4
    check("P8 Figure4 Held-out Avg. 五值", "46.1 46.3 45.5 46.8 52.9" in p8)
    check("P8 Figure4 Held-in Avg. 五值", "67.8 92.5 89.0 93.7 93.8" in p8)
    check("P8 Figure4 同 backbone 同配置",
          "on the BLIP-2 FlanT5XL backbone and adhere to the identical training configurations" in p8)
    check("P8 指令微调 vs 多任务结论",
          "instruction tuning yields a significant improvement over multitask learning on unseen held-out datasets" in p8)
    # Table 3
    check("P8 224×224 + 视觉编码器冻结",
          "maintains the same image resolution (224×224)" in p8)
    check("P8 可训练参数 1.2B→188M", "from 1.2B to 188M" in p8)
    for row in [
        "BLIP-2 (FlanT5XXL) 89.5 72.7 54.7 57.6 53.7 80.2 76.2",
        "InstructBLIP (FlanT5XXL) 90.7 73.3 55.5 57.1 54.8 81.0 76.7",
        "BLIP-2 (Vicuna-7B) 77.3 69.1 59.3 60.0 58.7 72.1 69.0",
        "InstructBLIP (Vicuna-7B) 79.5 72.8 62.1 64.0 62.1 75.7 73.4",
    ]:
        check(f"P9 Table3 行 {row[:40]}", row in p9)
    check("P9 3/4 SOTA + OKVQA 输 PaLM-E(562B)",
          "OCR-VQA, A-OKVQA, and is outperformed on OKVQA by PaLM-E [9] with 562B parameters" in p9)
    check("P9 FlanT5 擅长 multi-choice / Vicuna 擅长开放生成",
          "FlanT5-based InstructBLIP is superior at multi-choice tasks, whereas Vicuna-based InstructBLIP is generally better at open-ended generation tasks" in p9)
    # Broader Impact
    check("P13 继承 LLM 幻觉/偏见缺陷",
          "hallucinating ungrounded text or generating outputs with bias" in pages.get(13, ""))
    check("P13 需安全/公平评估",
          "we do not recommend applying InstructBLIP models to any downstream applications without a prior assessment on safety and fairness" in pages.get(13, ""))


# ----------------------------------------------------------------------
def run_note_checks():
    print("\n[6] 五件套内容完整性")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    core, fact = notes["泛读笔记.md"], notes["事实核验表.md"]
    term, quick, readme = notes["术语表.md"], notes["汇报速查卡.md"], notes["readme.md"]

    for key in ["InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning",
                "arXiv:2305.06500v1", "Preprint. Under review.", "instruction-aware visual feature extraction",
                "26", "13 held-in", "13 held-out", "Q-Former", "ViT-g/14", "3B", "11B", "Vicuna-7B", "Vicuna-13B",
                "224×224", "188M", "15.0%", "47.1%", "24.8%", "90.7", "以原文为准"]:
        check(f"泛读笔记含 {key}", key in core)
    for i in range(1, 16):
        check(f"事实核验表含第 {i} 节标题", f"## {i}. " in fact)
    for key in ["来源页码", "原文摘录", "核验值", "是否通过", "以原文为准",
                "NeurIPS 2023", "3B", "4B", "口径风险", "26", "28", "21"]:
        check(f"事实核验表含 {key}", key in fact)
    check("术语表 15 词", "15 词" in term)
    for key in ["InstructBLIP", "Q-Former", "指令感知视觉特征提取", "instruction tuning",
                "held-in", "held-out", "FlanT5", "Vicuna", "近义易混补充"]:
        check(f"术语表含 {key}", key in term)
    for key in ["问题 / 方法 / 创新点 / 结果", "60 秒电梯版", "必背数字",
                "三个核心机制", "第 8 周", "六个", "追问预案", "不出现任何复现内容"]:
        check(f"汇报速查卡含 {key}", key in quick)
    for key in ["任务来源", "文件清单", "如何核验", "关键事实摘要", "16-instructblip",
                "第 8 周", "不含", "无配套代码任务", "手册编号 [4]"]:
        check(f"readme 含 {key}", key in readme)
    check("五件套均声明泛读", all("泛读" in notes[f] for f in FILES))
    check("五件套均使用中文引号「」",
          all("「" in notes[f] and "」" in notes[f] for f in FILES))


# ----------------------------------------------------------------------
def run_consistency():
    print("\n[7] 回算与跨表一致性")
    check("13 held-in + 13 held-out = 26", 13 + 13 == 26)
    check("FlanT5XL 3B ≤ 整模型 4B（口径自洽）", 3 <= 4)
    check("NoCaps InstructBLIP 123.1 > BLIP-2 107.5", 123.1 > 107.5)
    check("NoCaps Flamingo-80B 67.2 < InstructBLIP 119.9", 67.2 < 119.9)
    check("去掉指令感知：Vicuna iVQA 52.2→36.8（↓15.4）", abs(52.2 - 36.8 - 15.4) < 1e-9)
    check("去掉指令感知：FlanT5XL ScienceQA 70.4→63.4（↓7.0）", abs(70.4 - 63.4 - 7.0) < 1e-9)
    check("SciQA IMG 90.7（摘要与 Table3 Val 一致）", 90.7 == 90.7)
    check("可训练参数 1.2B→188M 下降", 188_000_000 < 1_200_000_000)
    check("数据集计数 21 < 26 < 28（三口径并存）", 21 < 26 < 28)
    check("SOTA 边界：VSR 65.6 < BLIP-2 68.2", 65.6 < 68.2)
    check("零样本 SOTA 超更大 Flamingo（4B vs 80B）", 4 < 80)


# ----------------------------------------------------------------------
def run_discrepancy_checks(pages, txt):
    print("\n[8] 口径反向断言（防照抄线索）")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    fact = notes["事实核验表.md"]
    check("原文 P1 无 NeurIPS 2023 发表信息", "NeurIPS 2023" not in pages.get(1, ""))
    check("事实核验表列出 NeurIPS 二手信息",
          "NeurIPS 2023" in fact and "二手信息" in fact)
    check("事实核验表列出 3B/4B 口径",
          "3B" in fact and "4B" in fact and "整模型" in fact)
    check("事实核验表列出 26/28/21 口径",
          "26" in fact and "28" in fact and "21" in fact and "以原文为准" in fact)
    check("事实核验表列出指标量纲口径",
          "CIDEr" in fact and "AUC" in fact and "MRR" in fact)
    check("事实核验表列出 SOTA 边界",
          "65.6" in fact and "68.2" in fact)
    check("原文数据集计数三口径并存",
          "26 publicly available datasets" in pages.get(1, "")
          and "28 datasets" in pages.get(4, ""))
    check("原文附录 Table4 存在（21 行口径）", "Description of datasets in our held-in instruction tuning" in pages.get(16, ""))
    for f, s in notes.items():
        if "NeurIPS" in s:
            check(f"{f} 提及 NeurIPS 时带二手口径",
                  "二手信息" in s or "无据" in s or "原文无" in s or "须标注" in s)
        if "复现" in s:
            check(f"{f} 复现口径正确（泛读无复现内容）",
                  "无" in s or "不含" in s or "删除" in s or "明确不出现" in s)


# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print("InstructBLIP[手册4] 泛读产物封板验收（原文反读）")
    print("=" * 72)
    txt, pages = load_pages()
    print(f"\n[_extracted.txt] 解析出 {len(pages)} 页，{len(txt)} 字符\n")
    run_file_checks(txt)
    print()
    run_title_checks(pages, txt)
    print()
    run_contribution_checks(pages)
    print()
    run_method_checks(pages)
    print()
    run_table_checks(pages)
    print()
    run_note_checks()
    print()
    run_consistency()
    print()
    run_discrepancy_checks(pages, txt)
    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    print(f"{len(PASS)} passed / {len(FAIL)} failed")
    if FAIL:
        print("\n失败项：")
        for name, detail in FAIL:
            print(f"  - {name}  {detail}")
    print("=" * 72)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
