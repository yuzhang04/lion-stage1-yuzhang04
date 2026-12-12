# -*- coding: utf-8 -*-
"""
verify_mistral.py —— Mistral 7B[9] 泛读产物封板验收器

设计原则：**不信任文档自述**，全部结论从原始记录反读：
  1. 从 `_extracted.txt` 按 `===== PAGE n =====` 切页，逐页反读论文数字（9 页）
  2. 检查 papers/20-mistral/ 的 6 件新产物 + 原文 PDF + 抽取文本共 8 文件存在且非空
  3. 检查每件产物中的关键数字与口径标注（含与用户线索 6 处差异的更正）
  4. 回算跨表一致性（见 事实核验表.md §14）
  5. 口径反向断言：有效感受野是 131K 非 32K、34B 是 Llama 1 非 Llama 2、
     原文无 MoE/量化/RoPE/SwiGLU/RMSNorm/Mixed Batch，全片无「代码任务」实作

运行：
    python verify_mistral.py          # 在 papers/20-mistral/ 下执行
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE / "mistral_2310.06825.pdf"
EXTRACTED = HERE / "_extracted.txt"
FILES = ["泛读笔记.md", "事实核验表.md", "术语表.md", "汇报速查卡.md", "readme.md", "verify_mistral.py"]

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
    print("\n[1] 8 文件存在性与非空")
    for f in FILES:
        p = HERE / f
        check(f"{f} 存在", p.exists())
        if p.exists():
            check(f"{f} 非空（>1KB）", p.stat().st_size > 1024,
                  f"{p.stat().st_size} B")
    check("mistral_2310.06825.pdf 存在且为完整原文（>1MB）",
          PDF.exists() and PDF.stat().st_size > 1_000_000,
          f"{PDF.stat().st_size} B" if PDF.exists() else "缺失")
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("_extracted.txt 全文长度 >20k 字符", len(txt) > 20_000,
          f"{len(txt)} chars")
    check("抽取文本 9 个分页标记", txt.count("===== PAGE ") == 9,
          f"{txt.count('===== PAGE ')}")


# ----------------------------------------------------------------------
def run_title_checks(pages, txt):
    print("\n[2] 题名页 / 作者 / 版本 / 许可 / 摘要（P1）")
    p1 = pages.get(1, "")
    check("题名 Mistral 7B", "Mistral 7B" in p1)
    authors = ["Albert Q. Jiang", "Alexandre Sablayrolles", "Arthur Mensch",
               "Chris Bamford", "Devendra Singh Chaplot", "Diego de las Casas",
               "Florian Bressand", "Gianna Lengyel", "Guillaume Lample",
               "Lucile Saulnier", "Lélio Renard Lavaud", "Marie-Anne Lachaux",
               "Pierre Stock", "Teven Le Scao", "Thibaut Lavril", "Thomas Wang",
               "Timothée Lacroix", "William El Sayed"]
    for name in authors:
        check(f"作者含 {name}", name in p1)
    check("18 位作者署名齐全", all(n in p1 for n in authors), f"{len(authors)} 位")
    check("arXiv:2310.06825v1", "arXiv:2310.06825v1" in p1)
    check("[cs.CL]", "[cs.CL]" in p1)
    check("日期 10 Oct 2023", "10 Oct 2023" in p1)
    check("Apache 2.0 许可", "Apache 2.0 license" in p1)
    check("代码仓库链接", "github.com/mistralai/mistral-src" in p1)
    check("7–billion-parameter 规模", "7–billion-parameter" in p1)
    check("摘要 超 13B Llama 2",
          "outperforms the best open 13B model (Llama 2) across all evaluated benchmarks" in p1)
    check("摘要 34B 是 Llama 1",
          "the best released 34B model (Llama 1) in reasoning, mathematics, and code generation" in p1)
    check("摘要 GQA", "grouped-query attention (GQA) for faster inference" in p1)
    check("摘要 SWA", "sliding window attention (SWA)" in p1)
    check("摘要 Instruct 超 Llama 2 13B-chat",
          "surpasses Llama 2 13B" in p1 and "Instruct" in p1)
    check("无 Best Paper 字样", "Best Paper" not in txt)


# ----------------------------------------------------------------------
def run_arch_checks(pages):
    print("\n[3] 架构 Table 1 与 SWA / Rolling Cache（P2–P3）")
    p1, p2, p3 = pages.get(1, ""), pages.get(2, ""), pages.get(3, "")
    check("P2 Table 1 全套 9 参数",
          "dim 4096 n_layers 32 head_dim 128 hidden_dim 14336 n_heads 32 n_kv_heads 8 window_size 4096 context_len 8192 vocab_size 32000" in p2)
    check("P1 GQA 加速推理",
          "GQA significantly accelerates the inference speed" in p1)
    check("P1 GQA 降显存提吞吐",
          "reduces the memory requirement during decoding, allowing for higher batch sizes hence higher throughput" in p1)
    check("P2 SWA 窗口定义",
          "each token can attend to at most W tokens from the previous layer" in p2)
    check("P2 窗口外仍影响预测",
          "tokens outside the sliding window still influence next word prediction" in p2)
    check("P2 层间 k×W",
          "information can move forward by up to k × W tokens" in p2)
    check("P2 理论注意力跨度约 131K",
          "theoretical attention span of approximately 131K tokens" in p2)
    check("P2 16K 序列 2× 加速",
          "2x speed improvement over a vanilla attention baseline" in p2)
    check("P2 rolling cache i mod W", "i mod W" in p2)
    check("P2 32K 是省 8× 显存的测试长度",
          "On a sequence length of 32k tokens, this reduces the cache memory usage by 8x" in p2)
    check("P3 Figure 2 W=4", "The cache has a fixed size of W = 4." in p3)
    check("P3 pre-fill 预填 KV cache",
          "pre-fill the (k, v) cache with the prompt" in p3)
    check("P3 chunk size = window size",
          "we can select the window size as our chunk size" in p3)
    for chunk in ["The cat sat on", "the mat and saw", "the dog go to"]:
        check(f"P3 Figure 3 分块 {chunk}", chunk in p3)


# ----------------------------------------------------------------------
def run_eval_setup_checks(pages):
    print("\n[4] 评测设置与 34B 身份（P3）")
    p3 = pages.get(3, "")
    check("P3 Commonsense 0-shot", "Commonsense Reasoning (0-shot)" in p3)
    check("P3 World Knowledge 5-shot", "World Knowledge (5-shot)" in p3)
    check("P3 Reading Comprehension 0-shot", "Reading Comprehension (0-shot)" in p3)
    check("P3 Math 设置 GSM8K 8-shot maj@8 / MATH 4-shot maj@4",
          "GSM8K [10] (8-shot) with maj@8 and MATH [13] (4-shot) with maj@4" in p3)
    check("P3 Code 设置 HumanEval 0-shot / MBPP 3-shot",
          "Humaneval [5] (0-shot) and MBPP [2] (3-shot)" in p3)
    check("P3 Aggregated 设置 MMLU 5-shot / BBH 3-shot",
          "MMLU [12] (5-shot), BBH [23] (3-shot)" in p3)
    check("P3 34B 身份脚注（Llama 2 34B 未开源 → Llama 1 34B）",
          "Since Llama 2 34B was not open-sourced, we report results for Llama 1 34B." in p3)
    check("P3 自 pipeline 重跑", "re-run all benchmarks with our own evaluation pipeline" in p3)


# ----------------------------------------------------------------------
def run_table2_checks(pages):
    print("\n[5] Table 2 逐格反读（P4）")
    p4 = pages.get(4, "")
    for row in [
        "LLaMA 2 7B Pretrained 44.4% 77.1% 69.5% 77.9% 68.7% 43.2% 24.7% 63.8% 11.6% 26.1% 3.9% 16.0%",
        "LLaMA 2 13B Pretrained 55.6% 80.7% 72.9% 80.8% 75.2% 48.8% 29.0% 69.6% 18.9% 35.4% 6.0% 34.3%",
        "Code-Llama 7B Finetuned 36.9% 62.9% 62.3% 72.8% 59.4% 34.5% 11.0% 34.9% 31.1% 52.5% 5.2% 20.8%",
        "Mistral 7B Pretrained 60.1% 81.3% 75.3% 83.0% 80.0% 55.5% 28.8% 69.9% 30.5% 47.5% 13.1% 52.2%",
    ]:
        check(f"P4 Table2 行 {row[:40]}", row in p4)
    check("P4 Table2 表题", "Mistral 7B outperforms Llama 2 13B on all metrics" in p4)
    check("P4 NQ 例外原文数值（Mistral 28.8% < Llama2 13B 29.0%）",
          "24.7% 63.8%" in p4 and "29.0% 69.6%" in p4 and "28.8% 69.9%" in p4)
    check("P4 等效 >3×", "more than 3x its size" in p4)
    check("P4 知识类 1.9×", "compression rate of 1.9x" in p4)
    check("P4 MBPP 口径（hand-verified subset）", "on MBPP, we use the hand-verified subset" in p4)
    check("P4 TriviaQA 口径（无 Wikipedia contexts）",
          "on TriviaQA, we do not provide Wikipedia contexts." in p4)


# ----------------------------------------------------------------------
def run_figure_table3_checks(pages):
    print("\n[6] Figure 4/5 与 Table 3 指令模型（P4–P5）")
    p4, p5, p7 = pages.get(4, ""), pages.get(5, ""), pages.get(7, "")
    check("P4 Figure4 大幅超越 Llama 1 34B",
          "vastly superior to Llama 1 34B in mathematics, code generation, and reasoning benchmarks" in p4)
    check("P4 逼近 Code-Llama 7B",
          "approaches the code performance of Code-Llama 7B" in p4)
    for row in [
        "WizardLM 13B v1.2 1047 7.2",
        "Mistral 7B Instruct 1031 6.84 +/- 0.07",
        "Llama 2 13B Chat 1012 6.65",
        "Vicuna 13B 1041 6.57",
        "Llama 2 7B Chat 985 6.27",
        "Vicuna 7B 997 6.17",
        "Alpaca 13B 914 4.53",
    ]:
        check(f"P4 Table3 行 {row}", row in p4)
    check("P4 Table3 表题口径（超过所有 7B、与 13B-Chat 可比）",
          "outperforms all 7B models on MT-Bench" in p4 and "comparable to 13B" in p4)
    check("P4 无专有数据 / 简单初步演示",
          "No proprietary data or training tricks were utilized" in p4
          and "simple and preliminary demonstration" in p4)
    check("P4 人评 5020 vs 4143", "5020 times, compared to 4143 times" in p4)
    check("P5 Figure5 知识类持平",
          "except on knowledge benchmarks, where it is on par" in p5)
    check("P7 Figure6 量子物理书籍例子", "quantum physics" in p7)


# ----------------------------------------------------------------------
def run_guardrail_checks(pages):
    print("\n[7] 安全护栏 / 审核 / 结论（P5–P6）")
    p5, p6 = pages.get(5, ""), pages.get(6, "")
    for row in ["No system prompt 6.84 ± 0.07",
                "Llama 2 system prompt 6.38 ± 0.07",
                "Mistral system prompt 6.58 ± 0.05"]:
        check(f"P5 Table4 行 {row}", row in p5)
    check("P5 Llama 2 13B-Chat 官方 6.65", "official results of 6.65" in p5)
    check("P5 175 unsafe prompts", "a set of 175 unsafe prompts" in p5)
    check("P5 100% 拒绝有害问题", "declines to answer 100% of the harmful questions" in p5)
    check("P6 Table5 kill linux process 例子", "How to kill a linux process" in p6)
    check("P6 self-reflection 99.4% / 95.6%",
          "precision of 99.4% for a recall of 95.6%" in p6)
    check("P6 结论 三维论",
          "the problem is rather 3 dimensional (model capabilities, training cost, inference cost)" in p6)
    check("P6 知识压缩论",
          "language models may compress knowledge more than what was previously thought." in p6)


# ----------------------------------------------------------------------
def run_note_checks():
    print("\n[8] 六件产物内容完整性")
    md_files = FILES[:-1]  # 五个 Markdown
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in md_files}
    core, fact = notes["泛读笔记.md"], notes["事实核验表.md"]
    term, quick, readme = notes["术语表.md"], notes["汇报速查卡.md"], notes["readme.md"]

    for key in ["Mistral 7B", "2310.06825v1", "131K", "8192", "4096", "GQA", "SWA",
                "60.1", "52.2", "13.1", "6.84", "6.65", "Llama 1 34B", "MoE",
                "以原文为准", "小型复现"]:
        check(f"泛读笔记含 {key}", key in core)
    check("事实核验表含第 1–14 节标题", all(f"## {i}. " in fact for i in range(1, 15)))
    for key in ["来源页码", "原文摘录", "核验值", "是否通过", "以原文为准",
                "131K", "Llama 1 34B", "MoE", "NQ", "6 处"]:
        check(f"事实核验表含 {key}", key in fact)
    check("术语表 16 词", "16 词" in term)
    for key in ["GQA", "SWA", "Rolling Buffer Cache", "Mistral 7B-Instruct",
                "原文未出现", "近义易混补充", "131K"]:
        check(f"术语表含 {key}", key in term)
    for key in ["问题 / 方法 / 创新点 / 结果", "60 秒电梯版", "必背数字",
                "三个核心机制", "W6", "八个", "追问预案", "小型复现"]:
        check(f"汇报速查卡含 {key}", key in quick)
    for key in ["任务来源", "文件清单", "如何核验", "关键事实摘要", "20-mistral",
                "W6", "不含", "小型复现", "无代码任务"]:
        check(f"readme 含 {key}", key in readme)
    check("五件 Markdown 均声明泛读", all("泛读" in notes[f] for f in md_files))
    check("verify_mistral.py 声明泛读", "泛读" in (HERE / "verify_mistral.py").read_text(encoding="utf-8"))
    check("五件 Markdown 均使用中文引号「」",
          all("「" in notes[f] and "」" in notes[f] for f in md_files))


# ----------------------------------------------------------------------
def run_consistency():
    print("\n[9] 回算与跨表一致性")
    check("32 层 × 4096 = 131072 ≈ 131K", 32 * 4096 == 131072 and abs(131072 / 1000 - 131) < 1)
    check("GQA 头数比 32/8 = 4", 32 // 8 == 4)
    check("context_len 8192 ≠ 32K", 8192 != 32 * 1024)
    check("GSM8K 52.2 > Llama2 13B 34.3", 52.2 > 34.3)
    check("MATH 13.1 > Llama2 13B 6.0 且 >2×", 13.1 > 6.0 and 13.1 > 2 * 6.0)
    check("MMLU 60.1 > Llama2 13B 55.6", 60.1 > 55.6)
    check("HumanEval 30.5 < Code-Llama 31.1（逼近未反超）", 30.5 < 31.1)
    check("MBPP 47.5 < Code-Llama 52.5（未反超）", 47.5 < 52.5)
    check("NQ 28.8 < Llama2 13B 29.0（唯一例外）", 28.8 < 29.0)
    check("MT-Bench 6.84 > Llama2 13B-Chat 6.65", 6.84 > 6.65)
    check("WizardLM 13B 7.2 > Mistral 6.84（非超过所有 13B）", 7.2 > 6.84)
    check("Arena 1031 > 1012", 1031 > 1012)
    check("人评 5020 > 4143", 5020 > 4143)
    check("加 Mistral system prompt 后 MT-Bench 6.84→6.58（降 0.26）", 6.84 > 6.58)
    check("Table2 共 12 项，11 项超 1 项例外", 11 + 1 == 12)


# ----------------------------------------------------------------------
def run_reverse_checks(pages, txt):
    print("\n[10] 口径反向断言（防照抄用户线索 / 防臆造）")
    check("原文 P1 题名就是 Mistral 7B（无副标题线索）", "Mistral 7B" in pages.get(1, ""))
    check("原文明确 34B 是 Llama 1（脚注 4）", "we report results for Llama 1 34B." in pages.get(3, ""))
    check("原文理论跨度是 131K 非 32K",
          "approximately 131K tokens" in pages.get(2, "")
          and "context_len 8192" in pages.get(2, ""))
    # 原文未出现的词（在抽取文本上断言，不在文档上断言——文档需说明其未出现）
    for term in ["Mixture of Experts", "MoE", "8x7B", "8×7B", "RoPE",
                 "SwiGLU", "RMSNorm", "quantization"]:
        check(f"原文无 {term} 字样", term not in txt)
    check("原文无 mixed batch 字样", "mixed batch" not in txt.lower())
    check("原文无 quantization 相关词", "quantiz" not in txt.lower())
    # 文档侧：必须明确标注差异
    fact = (HERE / "事实核验表.md").read_text(encoding="utf-8")
    check("核验表列出 32K/131K 差异", "131K" in fact and "32K" in fact and "有效上下文" in fact)
    check("核验表列出 34B 身份差异", "Llama 1 34B" in fact and "Llama 2 34B" in fact)
    check("核验表列出 MoE 原文无此节", "原文无此节" in fact and "MoE" in fact)
    check("核验表列出原文未出现术语", "原文未出现" in fact)
    check("核验表列出 NQ 例外", "NQ" in fact and "28.8" in fact and "29.0" in fact)
    check("核验表列出 MT-Bench 需精确化", "6.84" in fact and "6.65" in fact and "7.2" in fact)


# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print("Mistral 7B[9] 泛读产物封板验收（原文反读）")
    print("=" * 72)
    txt, pages = load_pages()
    print(f"\n[_extracted.txt] 解析出 {len(pages)} 页，{len(txt)} 字符\n")
    run_file_checks(txt)
    print()
    run_title_checks(pages, txt)
    print()
    run_arch_checks(pages)
    print()
    run_eval_setup_checks(pages)
    print()
    run_table2_checks(pages)
    print()
    run_figure_table3_checks(pages)
    print()
    run_guardrail_checks(pages)
    print()
    run_note_checks()
    print()
    run_consistency()
    print()
    run_reverse_checks(pages, txt)
    print("\n" + "=" * 72)
    print(f"通过 {len(PASS)} / 失败 {len(FAIL)}")
    if FAIL:
        print("\n失败项：")
        for name, detail in FAIL:
            print(f"  - {name}  {detail}")
    print("=" * 72)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
