# -*- coding: utf-8 -*-
"""
verify_sd.py — LDM / Stable Diffusion [17]* 精读档案反读校验器
铁律：从机器可核验的原始产物（_extracted.txt 逐页文本 + code-tasks/14-diffusion-toy/metrics.json）
反读，核对档案中每个数字与口径是否与原始产物一致；只读，不重跑复现脚本。
用法：python verify_sd.py   （在 papers/15-stable-diffusion/ 目录下运行）
"""
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PDF = BASE / "sd_2112.10752.pdf"
EXTRACTED = BASE / "_extracted.txt"
METRICS = BASE.parent.parent / "code-tasks" / "14-diffusion-toy" / "metrics.json"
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
    check("PDF 大小 = 40,842,586 字节", PDF.exists() and PDF.stat().st_size == 40842586)
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("metrics.json 存在", METRICS.exists())
    for f in FILES:
        p = BASE / f
        check(f"五件套存在 {f}", p.exists() and p.stat().st_size > 1000)
    check("目录仅含 8 个归档文件（未触碰其他文件）",
          len([p for p in BASE.iterdir() if p.is_file()]) == 8)

    txt = EXTRACTED.read_text(encoding="utf-8")
    check("抽取文本字符数 101,657", len(txt) == 101657)
    parts = re.split(r"=+\s*PAGE\s+(\d+)\s*=+", txt)
    pmap = {int(parts[i]): norm(parts[i + 1]) for i in range(1, len(parts), 2)}
    check("原文 45 页", len(pmap) == 45)
    check("页码标记 1..45 连续", sorted(pmap) == list(range(1, 46)))

    notes = {f: (BASE / f).read_text(encoding="utf-8") for f in FILES}
    main_notes, fact, gloss, card, readme = (notes[FILES[0]], notes[FILES[1]],
                                             notes[FILES[2]], notes[FILES[3]],
                                             notes[FILES[4]])
    all_notes = "".join(notes.values())
    m = json.loads(METRICS.read_text(encoding="utf-8"))

    # ---------- 1. 题名页 / 作者 / 版本 / 摘要 headline（P1–P2） ----------
    p1 = pmap[1]
    check("P1 题名", "High-Resolution Image Synthesis with Latent Diffusion Models" in p1)
    for a in ["Robin Rombach", "Andreas Blattmann", "Dominik Lorenz",
              "Patrick Esser", "Bj¨orn Ommer"]:
        check(f"P1 作者 {a}", a in p1)
    check("P1 前两位共同一作", "The first two authors contributed equally" in p1)
    check("P1 arXiv v2 戳", "arXiv:2112.10752v2" in p1)
    check("P1 v2 日期 13 Apr 2022", "13 Apr 2022" in p1)
    check("P1 项目主页", "github" in p1 and "latent-diffusion" in p1)
    for k in ["latent space of powerful pretrained autoencoders",
              "cross-attention layers into the model architecture",
              "1000 V100 days"]:
        check(f"P1 摘要/正文 {k}", k in p1)
    p2 = pmap[2]
    for k in ["producing 50k samples takes approximately 5 days",
              "25 - 1000 steps", "perceptual compression stage",
              "semantic compression", "10242 px"]:
        check(f"P2 动机/贡献 {k}", k in p2)

    # ---------- 2. 方法：感知压缩 / 潜空间扩散 / 条件机制（P3–P5） ----------
    p3 = pmap[3]
    for k in ["autoencoder trained by combination of a perceptual loss",
              "patch-based"]:
        check(f"P3 感知压缩 {k}", k in p3)
    p4 = pmap[4]
    for k in ["z = E(x)", "f = H/h = W/w", "different downsampling factors",
              "LDM = Ex", "LLDM :=", "time-conditional UNet",
              "Attention(Q, K, V ) = softmax", "Q = W", "KL-reg.", "VQ-reg.",
              "domain speci"]:
        check(f"P4 架构/公式 {k}", k in p4)
    p5 = pmap[5]
    for k in ["f ∈{1, 2, 4, 8, 16, 32}", "gap of 38",
              "LDM-4 and -8 offer the best conditions",
              "new state-of-the-art FID of 5.11",
              "are jointly optimized via Eq. 3"]:
        check(f"P5 消融/条件 {k}", k in p5)

    # ---------- 3. Table 1 逐格（P6） ----------
    p6 = pmap[6]
    for n in ["LSUN-Bedrooms", "LSUN-Churches", "LDM-4 (ours, 200-s)",
              "LDM-8∗(ours, 200-s)", "2.95", "4.02", "5.11", "4.98",
              "N-s refers to N sampling steps with the DDIM"]:
        check(f"P6 Table1 逐格 {n}", n in p6)
    # Table 2（P6）
    for n in ["Text-Conditional Image Synthesis", "LDM-KL-8-G", "12.63",
              "30.29", "1.45B", "23.31", "250 DDIM steps", "GLIDE", "6B"]:
        check(f"P6 Table2 逐格 {n}", n in p6)

    # ---------- 4. Table 3 与训练数据（P7） ----------
    p7 = pmap[7]
    for n in ["3.60", "247.67", "10.56", "400M", "LAION-400M",
              "BERT-tokenizer", "1.45B parameter", "ADM-G", "4.59",
              "250 steps, c.f.g [32], s = 1.5"]:
        check(f"P7 Table3/§4.3.1 {n}", n in p7)

    # ---------- 5. 附录 Table 8 / 超参（P21、P24） ----------
    p21 = pmap[21]
    for n in ["0.58", "27.43", "32.01", "4.98", "Table 8"]:
        check(f"P21 Table8 {n}", n in p21)
    p24 = pmap[24]
    for n in ["Diffusion steps", "Noise Schedule", "linear", "1000", "274M"]:
        check(f"P24 超参 {n}", n in p24)

    # ---------- 6. headline 回算 ----------
    check("回算 f=4 空间压缩比 256/64 = 4", 256 / 64 == 4)
    check("回算 f=4 元素压缩比 16", abs((256 * 256 * 3) / (64 * 64 * 3) - 16) < 1e-9)
    check("回算 ᾱ_T 数量级 4.04e-05", abs(m["alpha_bar_T"] - 4.04e-05) < 1e-6)
    check("回算 naive/oracle 比 ≈ 3.9e7",
          m["naive_rel_err"]["1000"] / m["oracle_max_rel_err"] > 1e7)
    check("交叉 Figure1↔Table8：PSNR 27.4 ↔ 27.43",
          "27.4" in p1 and "27.43" in p21)
    check("交叉 Table1↔P5：5.11 两处一致", "5.11" in p5 and "5.11" in p6)
    check("交叉 Table2↔P7：1.45B 两处一致", "1.45B" in p6 and "1.45B parameter" in p7)

    # ---------- 7. metrics.json 反读（DDPM 小型复现，只读不重跑） ----------
    paper = m["paper"]
    check("metrics 基线论文 DDPM/2006.11239",
          "Denoising Diffusion" in paper["title"] and paper["arxiv"] == "2006.11239")
    check("metrics T = 1000", paper["T"] == 1000)
    check("metrics beta1 = 0.0001", abs(paper["beta1"] - 0.0001) < 1e-12)
    check("metrics betaT = 0.02", abs(paper["betaT"] - 0.02) < 1e-12)
    check("metrics schedule = linear", paper["schedule"] == "linear")
    check("metrics alpha_bar_1 ≈ 0.9999", abs(m["alpha_bar_1"] - 0.9999) < 1e-4)
    check("metrics alpha_bar_T ≈ 4.04e-05", abs(m["alpha_bar_T"] - 4.04e-05) < 1e-6)
    check("metrics oracle_max_rel_err ≈ 4.1e-06",
          abs(m["oracle_max_rel_err"] - 4.1e-06) < 1e-7)
    check("metrics naive t=1 ≈ 0.010", abs(m["naive_rel_err"]["1"] - 0.010) < 1e-3)
    check("metrics naive t=1000 ≈ 159.9",
          abs(m["naive_rel_err"]["1000"] - 159.9) < 0.1)
    check("metrics naive 单调递增", m["naive_monotone_increasing"] is True)
    check("metrics wall_seconds = 6.0（不是 1.8/7.4）", m["wall_seconds"] == 6.0)
    check("metrics limit_seconds = 1080", m["limit_seconds"] == 1080)
    check("metrics pass = true", m["pass"] is True)

    # ---------- 8. FID 口径反向断言（本项目 PPT 错误修正） ----------
    for f in FILES:
        s = notes[f]
        if "2.95" in s:
            check(f"{f}: 2.95 必带 LSUN-Bedrooms 口径", "LSUN-Bedrooms" in s)
        if "12.63" in s:
            check(f"{f}: 12.63 必带 COCO 口径", "COCO" in s)
        if "3.60" in s:
            check(f"{f}: 3.60 必带 ImageNet 口径", "ImageNet" in s)
    check("核验表写明 2.95 非 COCO 文生图",
          ("非 COCO" in fact or "不是 COCO" in fact) and "LSUN-Bedrooms" in fact)
    check("术语表写明 2.95 非 COCO 文生图", "非 COCO" in gloss and "LSUN-Bedrooms" in gloss)
    check("速查卡写明 2.95 不是 COCO 文生图",
          ("不是 COCO" in card or "非 COCO" in card) and "LSUN-Bedrooms" in card)
    check("readme 写明 2.95 不是 COCO 文生图",
          ("不是 COCO" in readme or "非 COCO" in readme) and "LSUN-Bedrooms" in readme)
    check("笔记写明 2.95 不是 COCO 文生图",
          ("不是 COCO" in main_notes or "绝不是 MS-COCO" in main_notes)
          and "LSUN-Bedrooms" in main_notes)
    check("全档案写明 4.02 = LSUN-Churches / LDM-8",
          all("LSUN-Churches" in notes[f] and "LDM-8" in notes[f]
              for f in [FILES[0], FILES[1], FILES[2], FILES[3], FILES[4]]))

    # ---------- 9. 复现口径反向断言（档案一致性） ----------
    check("全档案统一称「小型复现」", all("小型复现" in notes[f] for f in FILES))
    check("全档案均含 6.0 秒口径", all("6.0" in notes[f] for f in FILES))
    check("全档案均含 34/34 PASS", all("34/34" in notes[f] for f in FILES))
    check("全档案均含 ᾱ_T 4.04e-05 口径", all("4.04e-05" in notes[f] for f in FILES))
    check("全档案均含 oracle 4.1e-06 与 naive 159.9",
          all("4.1e-06" in notes[f] and "159.9" in notes[f] for f in FILES))
    check("核验表标注 1.8s 与 6.0s 冲突",
          "1.8" in fact and "6.0" in fact and "冲突" in fact)
    check("核验表标注重跑会改 wall_seconds",
          "7.4" in fact and "wall_seconds" in fact)
    check("核验表标注 β 端点出自 DDPM 非 LDM 正文",
          "DDPM" in fact and "非 LDM 正文" in fact)
    check("全档案明示复现非 LDM/FID 指标复现",
          all("FID" in notes[f] and "复现" in notes[f] for f in FILES))

    # ---------- 10. 五件套内容完整性 ----------
    for i in range(1, 11):
        check(f"精读笔记含第 {i} 章", f"## {i}." in main_notes)
    check("笔记含五段式对应表", "五段式" in main_notes and "汇报四部分" in main_notes)
    check("笔记含 20 题自测卡", "20 题" in main_notes and "自测卡" in main_notes)
    for k in ["感知压缩", "f=4", "潜空间", "Denoising U-Net", "cross-attention",
              "τθ", "concat", "Eq.(2)", "Eq.(3)", "2.95", "12.63", "3.60"]:
        check(f"精读笔记含关键内容 {k}", k in main_notes)
    for i in range(1, 14):
        check(f"事实核验表含第 {i} 节", f"## {i}." in fact)
    for k in ["来源页码", "原文摘录", "核验值", "是否通过"]:
        check(f"事实核验表表头含 {k}", k in fact)
    for k in ["LDM", "感知压缩", "f=4", "Denoising U-Net", "cross-attention",
              "τθ", "β", "DDIM", "CFG", "FID"]:
        check(f"术语表含 {k}", k in gloss)
    for k in ["60 秒电梯版", "四部分", "必背数字", "小型复现一句话口径",
              "坑", "追问预案", "接口"]:
        check(f"汇报速查卡含 {k}", k in card)
    for k in ["任务来源", "文件清单", "如何核验", "关键数字速查", "口径", "复现说明"]:
        check(f"readme 含 {k}", k in readme)
    check("论文题目在五件套中均可定位",
          all("Latent Diffusion Models" in notes[f] for f in FILES))

    print(f"\n===== verify_sd.py: {PASS} passed, {FAIL} failed =====")
    if FAIL:
        print("FAILURES:", " | ".join(FAILURES))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
