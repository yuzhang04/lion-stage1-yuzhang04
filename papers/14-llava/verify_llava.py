# -*- coding: utf-8 -*-
"""
verify_llava.py — LLaVA[14]* 精读档案反读校验器
铁律：从机器可核验的原始产物（_extracted.txt 逐页文本 + code-tasks/13-llava-proj/metrics.json + train.log）
反读，核对档案中每个数字与口径是否与原始产物一致。
用法：python verify_llava.py   （在 papers/14-llava/ 目录下运行）
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PDF = BASE / "llava_2304.08485.pdf"
EXTRACTED = BASE / "_extracted.txt"
PROJ = BASE.parent.parent / "code-tasks" / "13-llava-proj"
METRICS = PROJ / "metrics.json"
LOG = PROJ / "train.log"
FILES = ["精读笔记.md", "事实核验表.md", "术语表.md", "汇报速查卡.md", "readme.md"]

PASS = 0
FAIL = 0
FAILURES = []


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"[FAIL] {name}")


def norm(s):
    """PDF 连字归一化 + 断词合并 + 空白归一。"""
    for a, b in [("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"),
                 ("\ufb03", "ffi"), ("\ufb04", "ffl"), ("\u2212", "-"),
                 ("\u00ad", "")]:
        s = s.replace(a, b)
    s = re.sub(r"-\s*\n\s*", "", s)
    return re.sub(r"\s+", " ", s)


def main():
    # ---------- 0. 文件存在性与完整性 ----------
    check("PDF 存在且非空", PDF.exists() and PDF.stat().st_size > 1_000_000)
    check("PDF 大小 = 5,906,135 字节", PDF.exists() and PDF.stat().st_size == 5906135)
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("metrics.json 存在", METRICS.exists())
    check("train.log 存在", LOG.exists())
    for f in FILES:
        p = BASE / f
        check(f"五件套存在 {f}", p.exists() and p.stat().st_size > 1000)
    check("verify_llava.py 自身存在且非空",
          (BASE / "verify_llava.py").exists() and (BASE / "verify_llava.py").stat().st_size > 1000)
    check("目录仅含 8 个归档文件（未触碰其他文件）",
          len([p for p in BASE.iterdir() if p.is_file()]) == 8)

    txt = EXTRACTED.read_text(encoding="utf-8")
    check("抽取文本字符数 88,080", len(txt) == 88080)
    parts = re.split(r"=+\s*PAGE\s+(\d+)\s*=+", txt)
    pmap = {int(parts[i]): norm(parts[i + 1]) for i in range(1, len(parts), 2)}
    check("原文 25 页", len(pmap) == 25)
    check("页码标记 1..25 连续", sorted(pmap) == list(range(1, 26)))

    notes = {f: (BASE / f).read_text(encoding="utf-8") for f in FILES}
    main_notes, fact, gloss, card, readme = (notes[FILES[0]], notes[FILES[1]],
                                             notes[FILES[2]], notes[FILES[3]],
                                             notes[FILES[4]])
    all_notes = "".join(notes.values())
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    log = LOG.read_text(encoding="utf-8")

    # ---------- 1. 题名页 / 作者 / 版本 / 摘要 headline（P1） ----------
    p1 = pmap[1]
    check("P1 题名 Visual Instruction Tuning", "Visual Instruction Tuning" in p1)
    for a in ["Haotian Liu", "Chunyuan Li", "Qingyang Wu", "Yong Jae Lee"]:
        check(f"P1 作者 {a}", a in p1)
    check("P1 三单位", "University of Wisconsin" in p1 and "Microsoft Research" in p1
          and "Columbia University" in p1)
    check("P1 项目主页", "https://llava-vl.github.io" in p1)
    check("P1 arXiv v2 戳", "arXiv:2304.08485v2" in p1)
    check("P1 v2 日期 11 Dec 2023", "11 Dec 2023" in p1)
    check("P1 NeurIPS 2023 页脚", "NeurIPS 2023" in p1)
    check("P1 摘要 language-only GPT-4", "language-only GPT-4" in p1)
    check("P1 摘要 LLaVA 定义", "Large Language and Vision Assistant" in p1)
    check("P1 摘要 two evaluation benchmarks", "two evaluation benchmarks" in p1)
    check("P1 摘要 85.1%", "85.1%" in p1)
    check("P1 摘要 92.53%", "92.53%" in p1)

    # ---------- 2. GPT 辅助数据生成（P3–P4） ----------
    p3 = pmap[3]
    for k in ["COCO images", "Captions", "Bounding boxes", "symbolic representations",
              "conversation", "detailed description", "complex reasoning",
              "seed examples", "in-context-learning"]:
        check(f"P3 数据生成 {k}", k in p3)
    p4 = pmap[4]
    for k in ["158K unique language-image instruction-following samples",
              "58K in", "23K in", "77k in",
              "GPT-4 consistently provides higher quality", "spatial reasoning"]:
        check(f"P4 158K 数据 {k}", k in p4)

    # ---------- 3. 架构 Eq.1（P4） ----------
    for k in ["We choose Vicuna", "CLIP visual encoder ViT-L/14", "Zv = g(Xv)",
              "Hv = W · Zv", "with Zv = g(Xv)", "trainable projection matrix W",
              "word embedding space", "lightweight", "gated cross-attention", "Q-former"]:
        check(f"P4 架构 {k}", k in p4)

    # ---------- 4. 两阶段与超参（P5 / P20） ----------
    p5 = pmap[5]
    for k in ["keep both the visual encoder and LLM weights frozen", "θ = W",
              "compatible visual tokenizer", "filtered CC-595K subset for 1 epoch",
              "2e-3", "batch size of 128", "θ = {W",
              "always keep the visual encoder weights frozen",
              "LLaVA-Instruct-158K dataset for 3 epochs", "2e-5", "batch size of 32",
              "Multimodal Chatbot", "Science QA", "8× A100s", "###"]:
        check(f"P5 两阶段 {k}", k in p5)
    p20 = pmap[20]
    for k in ["filtered CC-595K subset for 1 epoch", "2e-3", "batch size of 128",
              "LLaVA-Instruct-158K dataset for 3 epochs", "2e-5", "batch size of 32",
              "Adam optimizer with no weight decay", "warmup ratio of 3%",
              "FSDP", "gradient checkpointing", "offloading is not used",
              "BF16 and TF32", "8× A100s", "within 4 hours", "within 10 hours"]:
        check(f"P20 训练配置 {k}", k in p20)
    p21 = pmap[21]
    check("P21 名词短语 108182", "108182" in p21)
    check("P21 过滤后 31423", "31423" in p21)

    # ---------- 5. LLaVA-Bench（P6–P7） ----------
    p6 = pmap[6]
    check("P6 GPT-4 裁判 1 到 10 分", "scale of 1 to 10" in p6)
    check("P6 ~80K 唯一图像", "80K unique images" in p6)
    p7 = pmap[7]
    for k in ["30 images from COCO-Val-2014", "90 questions",
              "24 images with 60 questions",
              "83.1", "75.3", "96.5", "85.1", "22.0", "24.0", "18.5", "21.5",
              "81.5", "73.3", "90.8", "81.9",
              "57.3", "52.5", "81.7", "67.3", "54.6", "29.1", "32.9", "38.1",
              "19.3", "19.0", "19.1", "+29%", "+48%", "bag of patches"]:
        check(f"P7 LLaVA-Bench {k}", k in p7)

    # ---------- 6. ScienceQA（P8–P9） ----------
    p8 = pmap[8]
    for k in ["21k multimodal multiple choice", "3 subjects, 26 topics, 127 categories, and 379 skills",
              "12726, 4241, and 4241", "90.92", "91.68", "82.69", "75.17", "7.52",
              "90.97", "92.53", "12 epochs", "before the last layer"]:
        check(f"P8 ScienceQA {k}", k in p8)
    p9 = pmap[9]
    for k in ["90.92", "89.96", "89.77", "85.81", "89.84", "5.11", "1.08",
              "0.96", "1.15", "24 epochs", "6 epochs", "13B",
              "first time that GPT-4 is used for model ensembling"]:
        check(f"P9 ScienceQA 消融 {k}", k in p9)

    # ---------- 7. 局限与 Broad Impact（P14） ----------
    p14 = pmap[14]
    for k in ["Hallucination", "Biases", "Energy consumption", "Evaluation complexities",
              "OpenAI Filter API", "NSFW Filter"]:
        check(f"P14 Broad Impact {k}", k in p14)

    # ---------- 8. headline 回算 ----------
    check("回算 58+23+77=158", 58 + 23 + 77 == 158)
    check("回算 GPT-4 提升 82.69-75.17=7.52", abs(82.69 - 75.17 - 7.52) < 1e-9)
    check("回算 from scratch 90.92-85.81=5.11", abs(90.92 - 85.81 - 5.11) < 1e-9)
    check("回算 最后层 90.92-89.96=0.96", abs(90.92 - 89.96 - 0.96) < 1e-9)
    check("回算 answer-first 90.92-89.77=1.15", abs(90.92 - 89.77 - 1.15) < 1e-9)
    check("回算 7B 90.92-89.84=1.08", abs(90.92 - 89.84 - 1.08) < 1e-9)
    check("回算 top-1 0.3245-0.1032≈0.2213", abs((0.3245 - 0.1032) - 0.2213) < 1e-9)
    check("交叉 P1↔P7：85.1 两处一致", "85.1%" in p1 and "85.1" in p7)
    check("交叉 P1↔P8：92.53 两处一致", "92.53%" in p1 and "92.53" in p8)

    # ---------- 9. metrics.json / train.log 复现数字 ----------
    paper = m["paper"]
    check("metrics paper 标题 Visual Instruction Tuning", paper["title"] == "Visual Instruction Tuning")
    check("metrics paper arxiv 2304.08485v2", paper["arxiv"] == "2304.08485v2")
    check("metrics paper Eq.1 Hv = W * Zv", "Hv = W * Zv" in paper["eq1"])
    check("metrics paper stage1 lr 0.002", paper["stage1_lr"] == 0.002)
    check("metrics paper stage1 epochs 1", paper["stage1_epochs"] == 1)
    check("metrics paper stage1 batch 128", paper["stage1_batch"] == 128)
    demo = m["demo"]
    check("metrics demo grid_tokens 64", demo["grid_tokens"] == 64)
    check("metrics demo vit_hidden 1024", demo["vit_hidden"] == 1024)
    check("metrics demo word_embed_dim 4096", demo["word_embed_dim"] == 4096)
    check("metrics demo epochs 3", demo["epochs"] == 3)
    check("metrics demo train_subset 8000", demo["train_subset"] == 8000)
    check("metrics demo seed 0", demo["seed"] == 0)
    check("metrics baseline_i2t_top1 ≈ 0.1032", abs(m["baseline_i2t_top1"] - 0.1032) < 1e-4)
    check("metrics final_i2t_top1 ≈ 0.3245", abs(m["final_i2t_top1"] - 0.3245) < 1e-4)
    check("metrics improvement_pt = 22.12", abs(m["improvement_pt"] - 22.12) < 1e-9)
    hist = m["history"]
    check("metrics history 3 epochs", len(hist) == 3)
    check("metrics ep1 top1 0.2476", abs(hist[0]["i2t_top1"] - 0.2476) < 1e-4)
    check("metrics ep2 top1 0.3075", abs(hist[1]["i2t_top1"] - 0.3075) < 1e-4)
    check("metrics ep3 top1 0.3245", abs(hist[2]["i2t_top1"] - 0.3245) < 1e-4)
    check("metrics 三 epoch loss 2.78/2.02/1.95 量级",
          abs(hist[0]["loss"] - 2.7812) < 1e-3 and abs(hist[1]["loss"] - 2.0187) < 1e-3
          and abs(hist[2]["loss"] - 1.9527) < 1e-3)
    check("metrics wall_seconds = 33.0（不是 15.9）", m["wall_seconds"] == 33.0)
    check("metrics limit_seconds = 1200", m["limit_seconds"] == 1200)
    fz = m["frozen_check"]
    check("metrics 视觉塔不可训练", fz["tower_params_trainable"] is False)
    check("metrics 词原型不可训练", fz["protos_trainable"] is False)
    check("metrics 仅 W+logit_scale 可训",
          "W (1024x4096)" in fz["trainable_only"] and "logit_scale" in fz["trainable_only"])
    check("metrics pass = true", m["pass"] is True)
    check("train.log 基线 0.1032", "0.1032" in log)
    check("train.log 最终 0.3245", "0.3245" in log)
    check("train.log 提升 +22.12pt", "+22.12pt" in log)
    check("train.log 耗时 33.0s", "33.0s" in log)
    check("论文原文无 InfoNCE（复现口径独有）", "InfoNCE" not in norm(txt))

    # ---------- 10. 口径反向断言（档案一致性） ----------
    check("五件套均写明 33.0 与 15.9 旧值",
          all("33.0" in notes[f] and "15.9" in notes[f] and "旧值" in notes[f] for f in FILES))
    check("五件套均写明 InfoNCE 且标注 ≠ 论文损失",
          all("InfoNCE" in notes[f] and "≠" in notes[f] for f in FILES))
    check("五件套均写明 158K/58K/23K/77K",
          all(all(k in notes[f] for k in ["158K", "58K", "23K", "77K"]) for f in FILES))
    check("五件套均含 Eq.1 或 Hv = W",
          all("Eq.1" in notes[f] or "Hv = W" in notes[f] for f in FILES))
    check("五件套均含 85.1 与 92.53 且注明相对分/集成",
          all("85.1" in notes[f] and "92.53" in notes[f] and "相对分" in notes[f]
              and "集成" in notes[f] for f in FILES))
    check("五件套均含 Oral 二手澄清",
          all("Oral" in notes[f] and "二手" in notes[f] for f in FILES))
    check("五件套均含小型复现字样", all("小型复现" in notes[f] for f in FILES))
    check("全档案均含论文题名", all("Visual Instruction Tuning" in notes[f] for f in FILES))
    check("事实核验表写明 85.1% 口径为相对分", "85.1% 口径" in fact and "相对分" in fact)
    check("事实核验表写明 92.53% 口径为集成", "92.53% 口径" in fact and "集成" in fact)
    check("事实核验表写明 InfoNCE≠论文 LM loss", "InfoNCE ≠ 论文 LM loss" in fact)
    check("事实核验表写明 15.9s 旧值", "15.9 s 旧值" in fact)
    check("口径清单含 3 处风险与 4 处来源澄清",
          "口径风险" in fact and "来源澄清" in fact and "②" in fact and "⑦" in fact)

    # ---------- 11. 五件套内容完整性 ----------
    for i in range(1, 13):
        check(f"事实核验表含第 {i} 节", f"## {i}." in fact)
    for k in ["来源页码", "原文摘录", "核验值", "是否通过"]:
        check(f"事实核验表表头含 {k}", k in fact)
    for k in ["LLaVA", "视觉指令", "投影矩阵 W", "CLIP ViT-L/14", "Vicuna",
              "两阶段", "158K", "InfoNCE", "白话"]:
        check(f"术语表含 {k}", k in gloss)
    for k in ["问题", "方法", "创新点", "结果", "60 秒电梯版", "必背数字",
              "小型复现一句话口径", "追问预案", "接口"]:
        check(f"汇报速查卡含 {k}", k in card)
    for k in ["任务来源", "文件清单", "如何核验", "关键数字速查", "复现说明",
              "W5", "2026/12/07", "不覆盖"]:
        check(f"readme 含 {k}", k in readme)
    check("笔记含 20 题自测卡", "20 题" in main_notes and "自测卡" in main_notes)
    check("笔记含逐节结构（1–10 章）",
          all(f"## {i}." in main_notes for i in range(1, 11)))
    check("笔记含三目标式小节（架构/两阶段/实验/复现）",
          all(k in main_notes for k in ["架构", "两阶段", "Eq.1", "ScienceQA", "小型复现"]))
    check("笔记含五段式对应表", "五段式与汇报四部分的对应关系" in main_notes)

    print(f"\n===== verify_llava.py: {PASS} passed, {FAIL} failed =====")
    if FAIL:
        print("FAILURES:", " | ".join(FAILURES))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
