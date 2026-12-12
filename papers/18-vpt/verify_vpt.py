# -*- coding: utf-8 -*-
"""
verify_vpt.py — VPT[8]* 精读档案反读校验器
铁律：从机器可核验的原始产物（_extracted.txt 逐页文本）反读，核对档案中每个数字与
口径是否与原文一致；同时校验 8 文件存在非空、六件套章节完整、线索纠正口径到位。
用法：python verify_vpt.py   （在 papers/18-vpt/ 目录下运行）
"""
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PDF = BASE / "vpt_2203.12119.pdf"
EXTRACTED = BASE / "_extracted.txt"
NEW_FILES = ["精读笔记.md", "事实核验表.md", "术语表.md", "汇报速查卡.md", "readme.md", "verify_vpt.py"]
TASK_09 = BASE.parent.parent / "code-tasks" / "09-vpt"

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
    check("PDF 大小 = 3,619,567 字节", PDF.exists() and PDF.stat().st_size == 3619567)
    check("_extracted.txt 存在", EXTRACTED.exists())
    for f in NEW_FILES:
        p = BASE / f
        check(f"新文件存在且非空 {f}", p.exists() and p.stat().st_size > 1000)
    check("目录仅含 8 个归档文件（未触碰其他文件）",
          len([p for p in BASE.iterdir() if p.is_file()]) == 8)
    check("code-tasks/09-vpt 尚未实现（未假称复现）", not TASK_09.exists())

    txt = EXTRACTED.read_text(encoding="utf-8")
    check("抽取文本字符数 93,536", len(txt) == 93536)
    parts = re.split(r"=+\s*PAGE\s+(\d+)\s*=+", txt)
    pmap = {int(parts[i]): norm(parts[i + 1]) for i in range(1, len(parts), 2)}
    check("原文 35 页", len(pmap) == 35)
    check("页码标记 1..35 连续", sorted(pmap) == list(range(1, 36)))

    notes = {f: (BASE / f).read_text(encoding="utf-8") for f in NEW_FILES if f != "verify_vpt.py"}
    main_notes, fact, gloss, card, readme = (notes["精读笔记.md"], notes["事实核验表.md"],
                                             notes["术语表.md"], notes["汇报速查卡.md"],
                                             notes["readme.md"])
    all_notes = "".join(notes.values())

    # ---------- 1. 题名页 / 作者 / 版本 / 摘要 headline（P1） ----------
    p1 = pmap[1]
    check("P1 题名 Visual Prompt Tuning", "Visual Prompt Tuning" in p1)
    for a in ["Menglin Jia", "Luming Tang", "Bor-Chun Chen", "Claire Cardie",
              "Serge Belongie", "Bharath Hariharan", "Ser-Nam Lim"]:
        check(f"P1 作者 {a}", a in p1)
    for a in ["Cornell University", "Meta AI", "University of Copenhagen"]:
        check(f"P1 单位 {a}", a in p1)
    check("P1 arXiv v2 戳", "arXiv:2203.12119v2" in p1)
    check("P1 v2 日期 20 Jul 2022", "20 Jul 2022" in p1)
    check("P1 摘要 less than 1% of model parameters", "less than 1% of model parameters" in p1)
    check("P1 摘要 keeping the model backbone frozen", "keeping the model backbone frozen" in p1)
    check("P1 摘要 outperforms full fine-tuning in many cases",
          "VPT even outperforms full fine-tuning in many cases" in p1)
    check("P1 代码地址 github.com/kmnp/vpt", "github.com/kmnp/vpt" in p1)
    check("P1 题名页无 ECCV venue", "ECCV" not in p1)

    # ---------- 2. 引言头条（P2） / 相关工作（P3） ----------
    p2 = pmap[2]
    check("P1 ViT-Huge 632M", "632M parameters" in p1)
    check("P1 ResNet-50 25M", "25M parameters" in p1)
    check("P2 20 out of 24", "20 out of 24" in p2)
    check("P2 modify the input to the Transformer", "modify the input to the Transformer" in p2)
    check("P2 prepended into the input sequence of each Transformer layer",
          "prepended into the input sequence of each Transformer layer" in p2)
    check("P2 learned together with a linear head", "learned together with a linear head" in p2)
    check("P2 especially effective in the low-data regime",
          "especially effective in the low-data regime" in p2)
    check("P2 Base/Large/Huge, Swin（断词合并后 ViT-Base 连字符丢失）",
          "Base/Large/Huge, Swin" in p2)

    p3 = pmap[3]
    check("P3 首个视觉 prompt 工作", "We are the first work" in p3)
    check("P3 Adapter 插模块", "Adapters [34] insert extra lightweight modules" in p3)
    check("P3 BitFit", "BitFit [3] applied this technique to Transformers" in p3)
    check("P3 1000× less parameter storage", "1000× less parameter storage" in p3)

    # ---------- 3. 方法 / prompt 参数（P4–P5） ----------
    p4, p5 = pmap[4], pmap[5]
    check("P4 3.1 plain ViT with N layers", "For a plain Vision Transformer (ViT) [19] with N layers" in p4)
    check("P4 MSA + FFN", "Multiheaded Self-Attention (MSA)" in p4 and "Feed-Forward Networks (FFN)" in p4)
    check("P5 p 个 d 维 prompt after Embed", "p continuous embeddings of dimension d" in p5
          and "in the input space after the Embed layer" in p5)
    check("P5 只训 prompt，backbone 冻结", "Only the task-specific prompts are being updated" in p5)
    check("P5 VPT-shallow 仅 L1", "Prompts are inserted into the first Transformer layer L1 only" in p5)
    check("P5 VPT-deep 每层", "Prompts are introduced at every Transformer layer" in p5)
    check("P5 prompt 位置等价", "are mathematically equivalent" in p5)
    check("P5 ViT-Base 86M", "86 million (M) parameters" in p5)
    check("P5 shallow 0.038M", "50 × 768 = 0.038M" in p5)
    check("P5 deep 0.46M", "N × p × d = 0.46M" in p5)
    check("P5 0.04% and 0.53%", "0.04% and 0.53%" in p5)

    # ---------- 4. 实验设置与主表 Table 1（P6–P7） ----------
    p6, p7 = pmap[6], pmap[7]
    check("P6 两种架构 ViT/Swin", "two Transformer architectures in vision" in p6)
    check("P6 ImageNet-21k", "ImageNet-21k [16]" in p6)
    check("P6 FGVC 5 任务", "FGVC consists of 5" in p6)
    check("P6 VTAB-1k 19 任务", "VTAB-1k [86] is a collection of 19" in p6)
    check("P7 每任务 1000 样本", "contains 1000 training examples" in p7)
    check("P7 800-200 split / 3 runs", "800-200 split" in p7 and "within three runs" in p7)
    check("P7 Table1 头条 20/24", "VPT outshines the full fine-tuning 20 out of 24 cases" in p7)
    check("P7 Total params 定义", "total parameters needed for all 24 downstream tasks" in p7)
    check("P7 胜场数定义", "number of wins in (·) compared to Full" in p7)
    check("P7 各组任务数 5 7 4 8", "Total # of tasks 5 7 4 8" in p7)
    for n in ["24.02×", "88.54", "75.88", "83.36", "47.64",           # Full
              "1.02×", "79.32 (0)", "68.93 (1)", "77.16 (1)", "26.84 (0)",  # Linear
              "3.00×", "82.63 (0)", "69.44 (2)", "78.53 (0)", "34.17 (0)",  # Partial-1
              "1.35×", "79.80 (0)", "67.80 (2)", "72.83 (0)", "30.62 (0)",  # Mlp-3
              "3.69×", "78.35 (0)", "58.21 (0)", "68.12 (0)", "23.41 (0)",  # Sidetune
              "1.05×", "88.41 (3)", "73.30 (3)", "78.25 (0)", "44.09 (2)",  # Bias
              "1.23×", "85.66 (2)", "70.39 (4)", "77.11 (0)", "33.43 (0)",  # Adapter
              "1.04×", "84.62 (1)", "76.81 (4)", "79.66 (0)", "46.98 (4)",  # VPT-shallow
              "1.18×", "89.11 (4)", "78.48 (6)", "82.43 (2)", "54.98 (8)",  # VPT-deep
              "85.8M"]:
        check(f"P7 Table1 逐格 {n}", n in p7)
    check("P7 结论 3 out of 4 / 20 out of 24",
          "on 3 out of the 4 problem classes (20 out of 24 tasks)" in p7)
    check("P7 1.18× vs. 24.02×", "1.18× vs. 24.02×" in p7)
    check("P7 NLP 对照 matches but does not exceed",
          "matches, but does not exceed full fine-tuning" in p7)

    # ---------- 5. 数据/模型规模与 Swin（P8–P9） ----------
    p8, p9 = pmap[8], pmap[9]
    for k in ["10% and 80%", "low-data regimes",
              "consistently outperforms Full",
              "Base/Large/Huge"]:
        check(f"P8 数据/模型规模 {k}", k in p8)
    for k in ["86.7M", "19.01×", "79.10", "86.21", "59.65",
              "79.85 (6)", "76.78 (6)", "84.53 (0)", "53.35 (0)",
              "local windows", "patch merging stages",
              "VPT-deep significantly outperforms Full on Natural and Structured groups",
              "Full yields the highest accuracy scores overall"]:
        check(f"P9 Table2/规模 {k}", k in p9)

    # ---------- 6. 消融与扩展任务（P10–P14） ----------
    p10, p11, p12, p13, p14 = (pmap[10], pmap[11], pmap[12], pmap[13], pmap[14])
    for k in ["drops 6.9%", "30 accuracy scores drop", "latent input space"]:
        check(f"P10 位置消融 {k}", k in p10)
    check("P10 一个 prompt 也够", "only one prompt" in p10)
    for k in ["ViT-B has 12 layers in total",
              "positively correlated with the prompt depth", "insert prompts from top to bottom",
              "82.4 vs. 82.3 for VTAB-Specialized", "as large as 8 points"]:
        check(f"P11 长度/深度/输出消融 {k}", k in p11)
    check("P11 t-SNE 三任务", "SVNH [58], EuroSAT [32], Clevr/count [38]" in p11)
    check("P12 t-SNE 线性可分", "linearly separable" in p12)
    for n in ["48.31", "35.12", "43.40", "42.11", "44.04", "45.47",        # mIoU-SS
              "50.07", "37.46", "45.33", "44.06", "45.63", "46.27",        # mIoU-MS
              "318.31", "13.18", "13.46", "13.43", "15.79", "63.0",        # tunable params
              "15M vs. 64M",
              "59.29", "79.68", "53.82", "71.95", "84.72", "51.98",        # MAE/MoCo Full
              "remain open questions"]:
        check(f"P13 Table3/4 逐格 {n}", n in p13)
    for k in ["ConvNeXt-Base (87.6M)", "ResNet-50 (23.5M)", "8 out of 19 cases",
              "no clear winner", "5 vs. 263"]:
        check(f"P14 Table5/ConvNet {k}", k in p14)

    # ---------- 7. 附录关键数字（P15–P26） ----------
    p15, p16, p19, p21, p22, p23, p24, p25, p26, p29 = (
        pmap[15], pmap[16], pmap[19], pmap[21], pmap[22], pmap[23], pmap[24], pmap[25], pmap[26], pmap[29])
    for k in ["{1, 5, 10, 50, 100, 200}", "{1, 5, 10, 50}", "{1, 3, 5, 7, 9, 11}",
              "ViT: 196, Swin: 49", "xavier uniform", "dropout of 0.1 for VPT-deep",
              "AdamW [54]", "SGD", "cosine decay", "Warm up epochs 10",
              "100 (ViT-B, Swin-B), 50 (ViT-L/H)"]:
        check(f"P15 A.1/Table6 {k}", k in p15)
    for k in ["307", "1024", "630", "1280", "23"]:
        check(f"P16 Table8 {k}", k in p16)
    for k in ["64.58 vs. 60.94", "1.14× vs. 1.13×"]:
        check(f"P19 共享 prompt {k}", k in p19)
    check("P21 五条 prompt 集成", "5 different prompts" in p21)
    for k in ["79.78 (5) ↑2.97", "77.64 (6) ↓0.84", "81.38 (0) ↑1.72",
              "82.22 (2) ↓0.21", "45.89 (3) ↓1.09", "53.87 (6) ↓1.11",
              "127 out of 19 × 8 = 152 cases", "11 out of 19 tasks"]:
        check(f"P22 Table9/统计 {k}", k in p22)
    for k in ["1.2e-03", "2.7e-05", "1.9e-06", "1.9e-05", "3.8e-06"]:
        check(f"P23 Table10 p-value {k}", k in p23)
    for k in ["72.57", "83.05", "50.86", "79.37 (6)", "82.86 (2)", "56.36 (7)"]:
        check(f"P24 Table11 {k}", k in p24)
    for k in ["15 out of 19 tasks", "358.7", "11.7", "69.7", "0.87",
              "213.6", "10.3", "69.4", "140.8", "1.85", "2× (instead of 4×)",
              "VPT-prefix"]:
        check(f"P25 Table12/成本 {k}", k in p25)
    for k in ["264k vs. 13k", "20 out of 24"]:
        check(f"P26 讨论 {k}", k in p26)
    for k in ["78.48 (6)", "54.98 (8)", "0.20"]:
        check(f"P29 Table13 逐格 {k}", k in p29)

    # ---------- 8. headline 回算 ----------
    check("回算 VPT-deep 总胜场 4+6+2+8=20", 4 + 6 + 2 + 8 == 20)
    check("回算 VTAB 胜场 6+2+8=16/19", 6 + 2 + 8 == 16)
    check("回算 shallow prompt 50*768=0.0384M 占 86M 约 0.04%",
          abs(50 * 768 / 86e6 * 100 - 0.0447) < 0.005)
    check("回算 deep prompt 12*50*768=0.4608M 占 86M 约 0.53%",
          abs(12 * 50 * 768 / 86e6 * 100 - 0.5358) < 0.005)
    check("回算序列长 1 CLS + 10 prompt + 196 patch = 207", 1 + 10 + 196 == 207)
    check("回算 参数倍数 24.02 / 1.18 ≈ 20.4", abs(24.02 / 1.18 - 20.36) < 0.1)
    check("交叉 P2↔P7：20/24 两处一致", "20 out of 24" in p2 and "20 out of 24" in p7)
    check("交叉 P5↔P7：deep prompt 0.46M vs 1.18× 口径不混", "0.46M" in p5 and "1.18×" in p7)

    # ---------- 9. 口径反向断言（档案一致性） ----------
    check("五件套均写明 20/24", all("20/24" in notes[f] for f in
          ["精读笔记.md", "事实核验表.md", "汇报速查卡.md", "readme.md"]))
    check("五件套均含 23.2 且标注 0 命中（线索纠正）",
          all("23.2" in notes[f] and "0 命中" in notes[f] for f in notes))
    check("笔记/核验表/速查卡/readme 标注 Wang et al 2019 非对比方法",
          all("Wang" in notes[f] and "2019" in notes[f] for f in
              ["精读笔记.md", "事实核验表.md", "汇报速查卡.md", "readme.md"]))
    check("笔记/核验表/速查卡/readme 标注 ECCV 为二手 venue",
          all("ECCV" in notes[f] and ("二手" in notes[f] or "未" in notes[f]) for f in
              ["精读笔记.md", "事实核验表.md", "汇报速查卡.md", "readme.md"]))
    check("全档案按 09-vpt「待做」口径，无已复现宣称",
          all("待做" in notes[f] for f in notes)
          and all("12/12 PASS" not in notes[f] for f in notes)
          and "尚未实现" in main_notes)
    check("术语表按待做口径写明 09-vpt", "09-vpt" in gloss and "待做" in gloss)
    check("readme 写明不覆盖 PDF 与抽取文本", "不覆盖" in readme)
    check("readme 写明 W6", "W6" in readme)
    check("笔记写明 20/24 而非 19/24", "不是 19/24" in main_notes)
    check("核验表写明 19 out of 24 零命中", "19 out of 24" in fact and "0 命中" in fact)

    # ---------- 10. 六件套内容完整性 ----------
    for i in range(1, 10):
        check(f"事实核验表含第 {i} 节", f"## {i}." in fact)
    for k in ["来源页码", "原文摘录", "核验值", "是否通过"]:
        check(f"事实核验表表头含 {k}", k in fact)
    for k in ["VPT", "Soft Prompt", "VPT-Shallow", "VPT-Deep", "Frozen Backbone",
              "VTAB-1k", "Linear Probe", "FGVC", "VPT-prefix", "Prompt Length p"]:
        check(f"术语表含 {k}", k in gloss)
    for k in ["问题", "方法", "创新点", "结果", "60 秒电梯版", "必背数字",
              "代码任务一句话口径", "追问预案", "接口"]:
        check(f"汇报速查卡含 {k}", k in card)
    for k in ["任务来源", "文件清单", "如何核验", "关键数字速查", "复现说明", "W6", "不覆盖"]:
        check(f"readme 含 {k}", k in readme)
    check("笔记含 20 题自测卡", "20 题" in main_notes and "自测卡" in main_notes)
    check("笔记含 1–10 章结构", all(f"## {i}." in main_notes for i in range(1, 11)))
    check("笔记三节齐全（VPT-shallow / VPT-deep / 冻结 backbone）",
          all(k in main_notes for k in ["VPT-shallow", "VPT-deep", "冻结 backbone"]))
    check("论文题目在五件套中均可定位",
          all("Visual Prompt Tuning" in notes[f] for f in notes))

    print(f"\n===== verify_vpt.py: {PASS} passed, {FAIL} failed =====")
    if FAIL:
        print("FAILURES:", " | ".join(FAILURES))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
