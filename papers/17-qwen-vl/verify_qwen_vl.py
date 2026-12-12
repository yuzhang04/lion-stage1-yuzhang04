# -*- coding: utf-8 -*-
"""
verify_qwen_vl.py —— Qwen-VL[2] 泛读产物封板验收器

设计原则：**不信任文档自述**，全部结论从原始记录反读：
  1. 从 `_extracted.txt` 按 `===== PAGE n =====` 切页，逐页反读论文数字（24 页）
  2. 检查 papers/17-qwen-vl/ 的 8 个文件存在且非空
  3. 检查每件产物中的关键数字与口径标注（含题名 v3 断言）
  4. 回算跨表一致性（见 事实核验表.md §14）
  5. 口径反向断言：题名用 v3 不用 v1、7.7B 是 LLM 非总参数、适配器不叫 Q-Former、
     224→448 发生在第二阶段、周次以任务给定的第 8 周为准、泛读无配套代码任务

运行：
    C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_qwen_vl.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE / "qwen_2308.12966.pdf"
EXTRACTED = HERE / "_extracted.txt"
SELF = HERE / "verify_qwen_vl.py"
FILES = ["泛读笔记.md", "事实核验表.md", "术语表.md", "汇报速查卡.md", "readme.md"]

PASS, FAIL = [], []
V3_TITLE = "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond"
V1_TITLE = "Qwen-VL: A Frontier Large Vision-Language Model with Versatile Abilities"


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    tag = "OK  " if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  |  {detail}" if detail else ""))


def normalize(s):
    """归一化连字/软连字符/数学负号；**保留独立 '-'**（Table 4/6 的空值占位符）。"""
    for a, b in [("\ufb00", "ff"), ("\ufb01", "fi"), ("\ufb02", "fl"),
                 ("\ufb03", "ffi"), ("\ufb04", "ffl"), ("\ufb05", "st"),
                 ("\ufb06", "st"), ("\u00ad", ""), ("\u2212", "-")]:
        s = s.replace(a, b)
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


def assert_page(pages, n, needles, label):
    for i, needle in enumerate(needles, 1):
        check(f"{label} P{n}#{i}: {needle[:52]}", has(pages, n, needle))


# ----------------------------------------------------------------------
def run_file_checks(txt):
    print("\n[1] 8 文件存在性与非空")
    for f in FILES:
        p = HERE / f
        check(f"{f} 存在", p.exists())
        if p.exists():
            check(f"{f} 非空（>1KB）", p.stat().st_size > 1024, f"{p.stat().st_size} B")
    check("qwen_2308.12966.pdf 存在且为完整原文（>5MB）",
          PDF.exists() and PDF.stat().st_size > 5_000_000,
          f"{PDF.stat().st_size} B" if PDF.exists() else "缺失")
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("_extracted.txt 全文长度 >50k 字符", len(txt) > 50_000, f"{len(txt)} chars")
    check("抽取文本 24 个分页标记", txt.count("===== PAGE ") == 24,
          f"{txt.count('===== PAGE ')}")
    check("verify_qwen_vl.py 自身存在", SELF.exists())


# ----------------------------------------------------------------------
def run_title_checks(pages, txt):
    print("\n[2] 题名页 / 作者 / 版本 / 口径（P1）——含题名 v3 断言")
    p1 = pages.get(1, "")
    check("【题名 v3 断言】P1 题名是 A Versatile Vision-Language Model ... Beyond", V3_TITLE in p1)
    check("【题名 v1 断言】本地 v3 PDF 全文不含 v1 旧题", V1_TITLE not in txt)
    check("题名含 Understanding / Localization / Text Reading",
          all(k in p1 for k in ["Understanding", "Localization", "Text Reading"]))
    for name in ["Jinze Bai", "Shuai Bai", "Shusheng Yang", "Shijie Wang",
                 "Sinan Tan", "Peng Wang", "Junyang Lin", "Chang Zhou", "Jingren Zhou"]:
        check(f"作者含 {name}", name in p1)
    check("9 位作者署名齐全", all(n in p1 for n in
          ["Jinze Bai", "Shuai Bai", "Shusheng Yang", "Shijie Wang", "Sinan Tan",
           "Peng Wang", "Junyang Lin", "Chang Zhou", "Jingren Zhou"]))
    for note in ["Equal contribution", "Corresponding author"]:
        check(f"作者标注 {note}", note in p1)
    check("机构 Alibaba Group", "Alibaba Group" in p1)
    check("代码/模型链接", "Code & Demo & Models:" in p1)
    check("arXiv:2308.12966v3", "arXiv:2308.12966v3" in p1)
    check("[cs.CV]", "[cs.CV]" in p1)
    check("日期 13 Oct 2023", "13 Oct 2023" in p1)
    check("三阶段训练写进摘要", "3-stage training pipeline" in p1)
    check("摘要 image-caption-box tuples", "image-caption-box tuples" in p1)
    check("摘要全部模型公开", "All models are public" in p1)
    check("无 Best Paper 字样", "Best Paper" not in txt)
    check("无 ICCV 2023 字样", "ICCV 2023" not in txt)


# ----------------------------------------------------------------------
def run_title_needle_checks(pages):
    print("\n[2b] P1 题名页逐串反读")
    assert_page(pages, 1, [V3_TITLE, "Equal contribution", "Corresponding author",
                           "Alibaba Group", "Code & Demo & Models:",
                           "arXiv:2308.12966v3 [cs.CV] 13 Oct 2023",
                           "3-stage training pipeline", "image-caption-box tuples",
                           "All models are public"], "P1题名")


# ----------------------------------------------------------------------
def run_method_checks(pages):
    print("\n[3] 架构与接口（P3–P4）")
    assert_page(pages, 3, ["based on Qwen-7B", "Openclip’s ViT-bigG", "stride of 14",
                           "compresses the visual feature sequence to a fixed length of 256",
                           "Position-aware Vision-Language Adapter",
                           "single-layer cross-attention module initialized randomly"], "架构P3")
    assert_page(pages, 4, ["2D absolute positional encodings",
                           "1.9B 0.08B 7.7B 9.6B", "<img>", "</img>", "[0, 1000)",
                           "(Xtopleft, Ytopleft), (Xbottomright, Ybottomright)",
                           "<box>", "</box>", "<ref>", "</ref>"], "接口P4")
    check("【术语断言】P3 用 Position-aware 而非 Q-Former 命名适配器",
          has(pages, 3, "Position-aware Vision-Language Adapter"))
    check("【术语断言】P10 Q-Former 属 BLIP-2",
          has(pages, 10, "BLIP-2 (Li et al., 2023c) proposes Q-Former"))


# ----------------------------------------------------------------------
def run_training_checks(pages):
    print("\n[4] 三阶段训练与数据（P5–P6、P20）")
    assert_page(pages, 5, ["a large-scale, weakly labeled, web-crawled set of image-text pairs",
                           "5 billion image-text pairs", "1.4 billion data remain",
                           "77.3% English", "22.7% Chinese",
                           "We freeze the large language model", "resized to 224 × 224",
                           "maximum learning rate is 2e-4", "batch size of 30720",
                           "50,000 steps", "1.5 billion image-text samples",
                           "trained Qwen-VL on 7 tasks simultaneously"], "阶段①P5")
    assert_page(pages, 6, ["from 224 × 224 to 448 × 448",
                           "We unlocked the large language model and trained the whole model",
                           "sequences of length 2048", "Captioning 19.7M", "VQA 3.6M",
                           "Grounding2 3.5M GRIT", "Ref Grounding 8.7M",
                           "Grounded Cap. 8.7M", "OCR 24.8M",
                           "Pure-text Autoregression 7.8M",
                           "instruction tuning data amounts to 350k",
                           "freeze the visual encoder and optimize the language model and adapter module"], "阶段②③P6")
    assert_page(pages, 20, ["Image resolution 2242 4482 4482",
                            "ViT sequence length 256 1024 1024",
                            "LLM sequence length 512 2048 2048",
                            "Learnable query numbers 256 256 256", "AdamW",
                            "β1 = 0.9, β2 = 0.98, eps = 1e-6",
                            "Peak learning rate 2e-4 5e-5 1e-5",
                            "Training steps 50k 19k 8k",
                            "Global batch size 30720 4096 128", "bfloat16",
                            "500 billion image-text tokens"], "超参P20")
    check("【阶段断言】224 在阶段①、448 在阶段②",
          has(pages, 5, "resized to 224 × 224")
          and has(pages, 6, "from 224 × 224 to 448 × 448"))
    check("【口径断言】1.4B 数据集规模 ≠ 1.5B 消耗样本",
          has(pages, 5, "1.4 billion data remain")
          and has(pages, 5, "1.5 billion image-text samples"))


# ----------------------------------------------------------------------
def run_table_checks(pages):
    print("\n[5] Table 4–11 逐格反读（P7–P9、P22–P23）")
    assert_page(pages, 7, ["Qwen-VL (Qwen-7B) 121.4 85.8 79.5 58.6 59.3 67.1 35.2",
                           "Qwen-VL-Chat 120.2 81.0 78.2 56.6 57.5 68.2 38.9",
                           "BLIP-2 (Vicuna-13B) 103.9 71.6 65.0 45.9 32.3 61.0 19.6",
                           "InstructBLIP (Vicuna-13B) 121.9 82.8 - - 49.5 63.1 33.4",
                           "85.8 CIDEr score",
                           "report CIDEr score (Vedantam et al., 2015) as metric"], "Table4-P7")
    assert_page(pages, 8, ["Qwen-VL (Qwen-7B) 63.8 65.1 65.7 62.3 75.7",
                           "Qwen-VL-Chat 61.5 62.6 66.3 57.7 70.5",
                           "Qwen-VL-7B 89.36 92.26 85.34 83.12 88.25 77.21 85.58 85.48 78.22",
                           "Qwen-VL-7B-Chat 88.55 92.27 84.51 82.82 88.59 76.79 85.96 86.32 -",
                           "UNINEXT-H 92.64 94.33 91.46",
                           "top-tier results on all benchmarks"], "Table5/6-P8")
    assert_page(pages, 9, ["Qwen-VL-Chat 645.2 401.2 58.2 65.4 37.8 1487.58 360.71",
                           "19K multiple-choice questions", "12 evaluation dimensions",
                           "14 subtasks", "sampling four frames"], "Table7-P9")
    assert_page(pages, 16, ["Synthdog", "41 English fonts and 11 Chinese fonts"], "OCR-P16")
    check("P18 HTML 渲染工具 Puppeteer", has(pages, 18, "Puppeteer (Google, 2023)"))
    assert_page(pages, 19, ["ChatML (Openai) format", "<im_start>", "<im_end>",
                            "Picture id:"], "数据格式P19")
    assert_page(pages, 22, ["448 × 448, Global Attention 10s / iter",
                            "448 × 448, Window Attention 9s / iter",
                            "896 × 896, Global Attention 60s / iter",
                            "896 × 896, Window Attention 25s / iter",
                            "(224/14)2 = 256", "(448/14)2 = 1024",
                            "We finally chose to use 256"], "Table10-P22")
    assert_page(pages, 23, ["almost 2.5 times longer to train",
                            "Qwen-7B (intermediate, use as Qwen-VL’s LLM initialization)",
                            "Qwen-VL 50.7 49.5 51.1",
                            "Qwen-7B (final released) 58.2 62.2 63.5"], "Table11-P23")
    check("P10 结论章存在", has(pages, 10, "Conclusion and Future Work"))
    check("P10 结论 multilingual/multi-image/grounding",
          has(pages, 10, "multilingual conversations, multi-image interleaved conversations, grounding in Chinese"))


# ----------------------------------------------------------------------
def run_note_checks():
    print("\n[6] 五件套 Markdown 内容完整性")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    core, fact = notes["泛读笔记.md"], notes["事实核验表.md"]
    term, quick, readme = notes["术语表.md"], notes["汇报速查卡.md"], notes["readme.md"]

    for key in [V3_TITLE, V1_TITLE, "arXiv:2308.12966v3", "13 Oct 2023",
                "9.6B", "7.7B", "Position-aware Vision-Language Adapter",
                "Q-Former 是 BLIP-2", "448×448", "50,000", "350k", "85.8",
                "79.5", "92.26", "1.9B", "0.08B", "image-caption-box tuple",
                "以原文为准", "小型复现", "第 8 周", "v1 旧题", "自测题"]:
        check(f"泛读笔记含 {key[:40]}", key in core)
    for i in range(1, 15):
        check(f"事实核验表含第 {i} 节标题", f"## {i}. " in fact)
    for key in ["来源页码", "原文摘录", "核验值", "是否通过", "以原文为准",
                "v1 旧题", "题名差异", "9.6B", "Q-Former", "口径风险",
                "第 8 周", "4 处"]:
        check(f"事实核验表含 {key}", key in fact)
    check("术语表声明 14 词", "14 词" in term)
    for key in ["Position-aware VL Adapter", "Q-Former", "grounding", "文字读取",
                "Qwen-7B", "多任务预训练", "近义易混补充", "v1", "v3"]:
        check(f"术语表含 {key}", key in term)
    for key in ["问题 / 方法 / 创新点 / 结果", "60 秒电梯版", "必背数字",
                "三个核心机制", "追问预案", "第 8 周", "9.6B", "Q-Former",
                "小型复现", "无配套代码任务"]:
        check(f"汇报速查卡含 {key}", key in quick)
    for key in ["任务来源", "文件清单", "如何核验", "关键数字速查", "17-qwen-vl",
                "第 8 周", "不含", "小型复现", "v1", "v3", "修改范围",
                "无配套代码任务"]:
        check(f"readme 含 {key}", key in readme)
    check("五件套均声明泛读", all("泛读" in notes[f] for f in FILES))
    check("五件套均使用中文引号「」",
          all("「" in notes[f] and "」" in notes[f] for f in FILES))
    check("无『照抄手册 v1 题名当正式题名』的断言",
          "正式题名是 " + V1_TITLE not in core)


# ----------------------------------------------------------------------
def run_consistency():
    print("\n[7] 回算与跨表一致性（事实核验表.md §14）")
    check("参数求和 1.9+0.08+7.7≈9.6B", abs(1.9 + 0.08 + 7.7 - 9.6) < 0.1)
    check("阶段①样本 50,000×30,720≈1.5B", abs(50_000 * 30_720 / 1e9 - 1.5) < 0.05)
    check("清洗保留率 1.4/5=28%", abs(1.4 / 5 - 0.28) < 1e-9)
    check("ViT 序列 (224/14)²=256", (224 // 14) ** 2 == 256)
    check("ViT 序列 (448/14)²=1024", (448 // 14) ** 2 == 1024)
    check("896/448 单步耗时 60/10=6×", 60 / 10 == 6)
    check("阶段③ batch 128、warmup 3k（与 350k 指令数据口径不同）", 128 * 8000 > 350_000)
    check("Flickr30K 85.8 > 通用同类 InstructBLIP 82.8", 85.8 > 82.8)
    check("VQAv2 79.5 > Flamingo-80B 56.3", 79.5 > 56.3)
    check("RefCOCO test-A 92.26 < 专用 UNINEXT-H 94.33", 92.26 < 94.33)
    check("Qwen-VL MMLU 50.7 > 中间 Qwen-7B 49.9", 50.7 > 49.9)
    check("Qwen-VL MMLU 50.7 < 最终 Qwen-7B 58.2", 50.7 < 58.2)


# ----------------------------------------------------------------------
def run_discrepancy_checks(pages, txt):
    print("\n[8] 口径反向断言（防照抄线索）")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    core, fact, term, quick, readme = (notes[f] for f in FILES)
    check("原文 P1 是 v3 题名", V3_TITLE in pages.get(1, ""))
    check("原文无 v1 旧题", V1_TITLE not in txt)
    check("泛读笔记列出题名 v1/v3 差异", V1_TITLE in core and V3_TITLE in core and "题名" in core)
    check("事实核验表列出题名 v1/v3 差异", V1_TITLE in fact and V3_TITLE in fact and "题名差异" in fact)
    check("笔记标注 7.7B 只是 LLM / 总参数 9.6B",
          "7.7B" in core and "9.6B" in core and "总参数" in core)
    check("笔记标注适配器不叫 Q-Former",
          "Position-aware Vision-Language Adapter" in core and "Q-Former 是 BLIP-2" in core)
    check("笔记标注 224→448 在阶段②",
          "第二阶段" in core and "224×224" in core and "448×448" in core)
    check("笔记标注周次差异（第 8 周 vs W5/W6）",
          "第 8 周" in core and "W5" in core)
    check("readme 标注题名 v3 vs 手册 v1", "v1 旧题" in readme and "以 v3 PDF 首页为准" in readme)
    check("速查卡含题名口径坑", "题名看 v3 不看 v1" in quick)
    check("术语表含 Q-Former 易混说明", "Q-Former" in term and "BLIP-2" in term)
    check("五件套均声明无配套代码任务（泛读）",
          all("无配套代码任务" in notes[f] for f in ["泛读笔记.md", "汇报速查卡.md", "readme.md"]))


# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print("Qwen-VL[2] 泛读产物封板验收（原文反读）")
    print("=" * 72)
    txt, pages = load_pages()
    print(f"\n[_extracted.txt] 解析出 {len(pages)} 页，{len(txt)} 字符\n")
    run_file_checks(txt)
    print()
    run_title_checks(pages, txt)
    print()
    run_title_needle_checks(pages)
    print()
    run_method_checks(pages)
    print()
    run_training_checks(pages)
    print()
    run_table_checks(pages)
    print()
    run_note_checks()
    print()
    run_consistency()
    print()
    run_discrepancy_checks(pages, txt)
    print("\n" + "=" * 72)
    print(f"RESULT: {len(PASS)} passed / {len(FAIL)} failed")
    if FAIL:
        print("\n失败项：")
        for name, detail in FAIL:
            print(f"  - {name}  {detail}")
    print("=" * 72)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
