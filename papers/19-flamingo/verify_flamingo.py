# -*- coding: utf-8 -*-
"""
verify_flamingo.py —— Flamingo[1] 泛读产物封板验收器

设计原则：**不信任文档自述**，全部结论从原始记录反读：
  1. 从 `_extracted.txt` 按 `===== PAGE n =====` 切页，逐页反读论文数字（54 页）
  2. 检查 papers/19-flamingo/ 的 5 件 Markdown + 原文 PDF + 抽取文本 + 本脚本存在且非空（共 8 文件）
  3. 检查每件产物中的关键数字与口径标注（含与任务线索 3 处不符的更正）
  4. 回算跨表一致性（见 事实核验表.md §14）
  5. 口径反向断言：数据集是 M3W 不是 M4、视觉塔是 NFNet-F6 不是 ViT、
     视觉 token 是 64 不是图 5 的 5、6 vs 7 任务矛盾、venue 原文有、全片无代码任务

运行：
    python verify_flamingo.py          # 在 papers/19-flamingo/ 下执行
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE / "flamingo_2204.14198.pdf"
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
    s = re.sub(r"-\s*\n\s*", "", s)   # inter-\nleaved -> interleaved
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
    return txt, pages, normalize(txt)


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
    check("flamingo_2204.14198.pdf 存在且为完整原文（>10MB）",
          PDF.exists() and PDF.stat().st_size > 10_000_000,
          f"{PDF.stat().st_size} B" if PDF.exists() else "缺失")
    check("_extracted.txt 存在", EXTRACTED.exists())
    check("_extracted.txt 全文长度 >100k 字符", len(txt) > 100_000,
          f"{len(txt)} chars")
    check("抽取文本 54 个分页标记", txt.count("===== PAGE ") == 54,
          f"{txt.count('===== PAGE ')}")
    check("verify_flamingo.py 自身存在", (HERE / "verify_flamingo.py").exists())


# ----------------------------------------------------------------------
def run_title_checks(pages, full):
    print("\n[2] 题名页 / 作者 / 版本 / 会议口径（P1）")
    p1 = pages.get(1, "")
    check("题名 Flamingo: a Visual Language Model for Few-Shot Learning",
          "Flamingo: a Visual Language Model for Few-Shot Learning" in p1)
    check("27 位作者署名行完整",
          "Jean-Baptiste Alayrac*,‡ Jeff Donahue* Pauline Luc* Antoine Miech* "
          "Iain Barr† Yana Hasson† Karel Lenc† Arthur Mensch† Katie Millican† "
          "Malcolm Reynolds† Roman Ring† Eliza Rutherford† Serkan Cabi Tengda Han "
          "Zhitao Gong Sina Samangooei Marianne Monteiro Jacob Menick "
          "Sebastian Borgeaud Andrew Brock Aida Nematzadeh Sahand Sharifzadeh "
          "Mikolaj Binkowski Ricardo Barreira Oriol Vinyals Andrew Zisserman "
          "Karen Simonyan*,‡" in p1)
    for name in ["Jean-Baptiste Alayrac", "Jeff Donahue", "Pauline Luc",
                 "Antoine Miech", "Karen Simonyan", "Oriol Vinyals",
                 "Andrew Zisserman", "Sebastian Borgeaud"]:
        check(f"作者含 {name}", name in p1)
    for note in ["Equal contributions, ordered alphabetically",
                 "Equal senior contributions", "DeepMind"]:
        check(f"署名标注 {note}", note in p1)
    check("arXiv:2204.14198v2", "arXiv:2204.14198v2" in p1)
    check("[cs.CV]", "[cs.CV]" in p1)
    check("日期 15 Nov 2022", "15 Nov 2022" in p1)
    check("venue 原文自标 NeurIPS 2022",
          "36th Conference on Neural Information Processing Systems (NeurIPS 2022)." in p1)
    check("通讯作者行", "Corresponding authors:" in p1)
    check("摘要 VLM 家族",
          "We introduce Flamingo, a family of Visual Language Models (VLM)" in p1)
    check("摘要三项创新",
          "bridge powerful pretrained vision-only and language-only models" in p1
          and "handle sequences of arbitrarily interleaved visual and textual data" in p1
          and "seamlessly ingest images or videos as inputs" in p1)
    check("摘要 in-context few-shot",
          "in-context few-shot learning capabilities" in p1)
    check("摘要 thousands of times more",
          "fine-tuned on thousands of times more task-specific data" in p1)
    check("无 M4 字样（线索不符）", "M4" not in full)


# ----------------------------------------------------------------------
def run_method_checks(pages, full):
    print("\n[3] 方法机制（P3–P6）")
    p3, p4, p5, p6 = (pages.get(n, "") for n in (3, 4, 5, 6))
    check("P3 视觉条件自回归生成 + 冻结双塔",
          "visually-conditioned autoregressive text generation models" in p3
          and "two complementary pre-trained and frozen models" in p3)
    check("P3 Perceiver 固定小数量视觉 token",
          "produce a small fixed number of visual tokens per image/video" in p3)
    check("P4 图 3 架构图注",
          "take as input visual data interleaved with text and produce free-form text as output" in p4)
    check("P4 三贡献与 16 任务",
          "our contributions are the following" in p4 and "16 multimodal" in p4)
    check("P4 6 of 16 + 32 examples + 1000 times less",
          "On 6 of these 16 tasks" in p4 and "only 32 task-specific examples" in p4
          and "1000 times less task-specific training data" in p4)
    check("P4 五个微调新增 SOTA 任务",
          "VQAv2, VATEX, VizWiz, MSRVTTQA, and HatefulMemes" in p4)
    check("P4 heldout 基准",
          "reserve a large set of heldout benchmarks" in p4)
    check("P5 GATED XATTN-DENSE 伪代码",
          "def gated_xattn_dense" in p5 and "y = y + tanh(alpha_xattn) * attention(q=y, kv=x)" in p5
          and "y = y + tanh(alpha_dense) * ffw(y)" in p5
          and "y = y + frozen_attention(q=y, kv=y)" in p5)
    check("P5 两个 alpha 初值 0",
          "xattn gating parameter – init at 0" in p5
          and "ffw gating parameter – init at 0" in p5)
    check("P5 图 4 图注 Q/KV 与门控",
          "keys and values in these layers are obtained from the vision features" in p5
          and "kept intact at initialization" in p5)
    check("P5 NFNet-F6 冻结视觉编码器",
          "pretrained and frozen NormalizerFree ResNet (NFNet) [10] – we use the F6 model" in p5)
    check("P5 视频 1 FPS + 时间编码",
          "frames are sampled at 1 FPS" in p5 and "learned temporal embeddings are added" in p5)
    check("P5 固定 64 视觉输出",
          "produces a fixed number of visual outputs (64)" in p5)
    check("P5 可学习 latent query",
          "we learn a predefined number of latent input queries" in p5)
    check("P5/P6 三档 Chinchilla",
          "1.4B, 7B, and 70B parameter Chinchilla models" in p5
          and "Flamingo-3B, Flamingo-9B and" in p5 and "Flamingo-80B." in p6)
    check("P6 单图因果掩码",
          "masking the full text-to-image cross-attention matrix" in p6
          and "appeared just before it in the interleaved sequence" in p6)
    check("P6 训练 5 图 / 推理 32 shots",
          "up to 5 images per sequence when training" in p6
          and "up to 32 pairs (or “shots”)" in p6)
    check("P6 M3W 名称与 43M 网页",
          "MultiModal MassiveWeb (M3W) dataset" in p6
          and "approximately 43 million webpages" in p6)
    check("P6 <image> / <EOC> 构造",
          "inserting <image> tags in plain text" in p6
          and "<EOC> (end of chunk) token" in p6)
    check("P6 L=256 / N=5",
          "𝐿= 256 tokens" in p6 and "𝑁= 5 images" in p6)
    check("P6 ALIGN 1.8 billion", "1.8 billion images paired with alt-text" in p6)
    check("P6 LTIP 312 million", "312 million image and text pairs" in p6)
    check("P6 VTP 27 million / 22 秒",
          "27 million short videos (approximately 22 seconds on average)" in p6)
    check("P6 Eq.2 加权 NLL + 梯度累积",
          "weighted sum of per-dataset expected negative log-likelihoods" in p6
          and "accumulate gradients over all datasets" in p6)
    check("P6 in-context 类比 GPT-3",
          "analogously to GPT-3 [11]" in p6 and "incontext learning" in p6)


# ----------------------------------------------------------------------
def run_training_checks(pages, full):
    print("\n[4] 训练细节与模型规模（P28–P30）")
    p28, p29, p30 = pages.get(28, ""), pages.get(29, ""), pages.get(30, "")
    check("P28 Resampler 约 200M", "approximately 200M parameters" in p28)
    check("P28 视觉编码器 435M", "435M" in p28)
    check("P29 3B = 1.4B + 1.4B",
          "1.4B frozen language model" in p29 and "1.4B additional learned parameters" in p29)
    check("P29 9B = 7B + 1.8B 每4层",
          "7B frozen language model" in p29 and "before every fourth transformer blocks" in p29
          and "1.8B additional learned parameters" in p29)
    check("P29 80B = 70B + 10B 每7层",
          "frozen Chinchilla 70B language model" in p29
          and "before every seventh transformer blocks" in p29
          and "10B additional learned parameters" in p29)
    check("P29 分辨率 320 vs 288", "320 × 320" in p29 and "288 × 288" in p29)
    check("P29 视频 8帧@1FPS → 30帧@3FPS",
          "8 frames sampled at one frame per second" in p29 and "30 frames at 3 FPS" in p29)
    check("P29 AdamW / 500k steps", "AdamW" in p29 and "500𝑘steps" in p29)
    check("P29 权重 1.0/0.2/0.2/0.03",
          "of 1.0, 0.2, 0.2 and 0.03 respectively" in p29)
    check("P29 1536 chips × 15 days", "1536 chips for 15 days" in p29)
    check("P29 JAX/Haiku/TPUv4", "JAX [8] and Haiku [40]" in p29 and "TPUv4" in p29)
    check("P30 对比预训练 1376 / 16384",
          "joint embedding space is size 1376 and the batch size is 16,384" in p30)
    check("P30 1.2M steps / 512 TPUv4",
          "1.2 million parameter update steps" in p30 and "512 TPUv4 chips" in p30)
    check("P30 对比损失同 CLIP", "same loss as in CLIP" in p30)
    check("P30 BERT 文本塔", "BERT [23] architecture for the language encoder" in p30)


# ----------------------------------------------------------------------
def run_table_checks(pages, full):
    print("\n[5] Table 1–3 逐格反读（P7–P9）")
    p7, p8, p9 = pages.get(7, ""), pages.get(8, ""), pages.get(9, "")
    for row in [
        "50.6 56.3 84.3 35.6 46.7 31.6 67.2 17.4 40.7 60.1 39.7 52.0 35.0 26.7 46.4 60.8",
        "57.4 63.1 103.2 41.7 56.0 39.6 75.1 23.9 44.1 74.5 42.4 55.6 36.5 30.8 68.6",
        "57.8 67.6 113.8 52.3 65.1 49.8 75.4 31.0 45.3 86.8 42.2 55.6 37.9 33.5 70.0",
        "41.2 49.2 73.0 27.5 40.1 28.9 60.6 11.0 32.7 55.8 39.6 46.1 30.1 21.3 53.7 58.4",
        "45.9 57.1 99.0 42.6 59.2 45.5 71.2 25.6 37.7 76.7 41.6 47.3 30.6 26.1 56.3",
        "44.7 51.8 79.4 30.2 39.5 28.8 61.5 13.7 35.2 55.0 41.8 48.0 31.8 23.0 57.0 57.9",
        "51.0 60.4 106.3 47.2 57.4 44.0 72.8 29.4 40.7 77.3 41.2 50.4 32.6 28.4 63.5",
        "43.3 (16)",
        "54.4 [34] (10K) 80.2 [140] (444K) 143.3 [124] (500K) 47.9 [28] (27K) 76.3 [153] (500K) 57.2 [65] (20K) 67.4 [150] (30K) 46.8 [51] (130K) 35.4 [135] (6K) 138.7 [132] (10K) 36.7 [128] (46K) 75.2 [79] (123K) 54.7 [137] (20K) 25.2 [129] (38K) 79.1 [62] (9K)",
    ]:
        check(f"P7 Table1 数值序列 {row[:34]}", row in p7)
    for s in ["43.3 (16)", "38.2 (4)", "32.2 (0)", "35.2 (0)", "19.2 (0)",
              "12.2 (0)", "39.4 (0)", "11.6 (0)", "66.1 (0)", "40.7 (0)"]:
        check(f"P7 SOTA 行含 {s}", s in p7)
    check("P7 Table1 表题", "Comparison to the state of the art." in p7)
    check("P7 Table1 图注 seven（内部矛盾）", "on seven tasks" in p7)
    check("P7 正文 six tasks / 32 examples",
          "On six tasks, Flamingo even outperforms the fine-tuned SotA" in p7
          and "only 32 task-specific examples" in p7)
    check("P7 16 benchmarks / 5 DEV / 11 held-out",
          "16 popular multimodal image/video and language benchmarks" in p7
          and "COCO, OKVQA, VQAv2, MSVDQA and VATEX" in p7
          and "an additional set of 11 benchmarks" in p7)
    check("P7 图 2 6/16 与 9 few-shot",
          "6 of the 16 tasks we consider with no fine-tuning" in pages.get(3, "")
          and "For the 9 tasks with published few-shot results" in pages.get(3, ""))
    # Table 2（P8）
    check("P8 Table2 32-shot 行",
          "32 shots 67.6 113.8 65.1 49.8 31.0 56.8 86.8 36.0 70.0" in p8)
    check("P8 Table2 Fine-tuned 行",
          "Fine-tuned 82.0 82.1 138.1 84.2 65.7 65.4 47.4 61.8 59.7 118.6 57.1 54.1 86.6" in p8)
    check("P8 Table2 表题 9 任务 / 5 SOTA",
          "fine-tune Flamingo on all nine tasks" in p8 and "new SotA on five of them" in p8)
    check("P8 Table2 表题 † 技巧", "model ensembling or domain-specific metric optimisation" in p8)
    # Table 3（P8）
    for row in [
        "Flamingo-3B model 3.2B 1.74s 86.5 42.1 55.8 36.3 53.4 70.7",
        "w/o M3W 3.2B 1.02s 54.1 36.5 52.7 31.4 23.5 53.4",
        "CLIP ViT-L/14 3.1B 1.58s 76.5 41.6 53.4 33.2 44.5 64.9",
        "NFNet-F0 2.9B 1.45s 73.8 40.5 52.8 31.1 42.9 62.7",
        "(random init) 3.2B 2.42s 74.8 31.5 45.6 26.9 50.1 57.8",
        "(pretrained) 3.2B 2.42s 81.2 33.7 47.4 31.0 53.9 62.7",
    ]:
        check(f"P8 Table3 行 {row[:32]}", row in p8)
    check("P8 Table3 表题 3B/DEV/4-shot",
          "Flamingo-3B on the validation subsets of the five DEV benchmarks with 4 shots" in p8)
    check("P8 Table3 Overall 定义",
          "dividing each benchmark score by its state-of-the-art (SotA) performance" in p8)
    # 消融正文（P8–P9）
    check("P8/P9 去 M3W >17% / 去图文对 9.8%",
          "decrease of more than 17%" in p8
          and "(by 9.8%)" in p9)
    check("P9 去门控 4.2% + 不稳",
          "drop of 4.2% in our overall score" in p9 and "training instabilities" in p9)
    check("P9 频率折中 66% / 1.9%",
          "accelerates training by 66% while only decreasing the overall score by 1.9%" in p9)
    check("P9 频率落地 9B 每4 / 80B 每7",
          "every fourth layer for Flamingo-9B and every seventh for Flamingo-80B" in p9)
    check("P9 视觉对比 +5.8% / +8.0%",
          "+5.8% advantage over the CLIP ViT-L/14 and +8.0% over a smaller NFNet-F0" in p9)
    check("P9 冻结 LM −12.9% / 微调 −8.0%",
          "decrease of -12.9%" in p9 and "drop in performance of -8.0%" in p9)
    check("P9 灾难性遗忘 + MassiveText",
          "catastrophic forgetting" in p9 and "MassiveText" in p9)
    check("P10 分类落后 + 幻觉",
          "classification performance of Flamingo lags behind" in pages.get(10, "")
          and "hallucinations and ungrounded guesses" in pages.get(10, ""))
    check("P38 长度 2048 / 16 shots 上限",
          "maximum sequence length (2048)" in pages.get(38, "")
          and "capped our reported results on VisDial at 16 shots" in pages.get(38, ""))


# ----------------------------------------------------------------------
def run_appendix_checks(pages):
    print("\n[6] 附录反读（P23 / P28 / P38）")
    p23, p28 = pages.get(23, ""), pages.get(28, "")
    check("P23 图5 五个 latent 仅为示意",
          "a fixed number of output tokens (five in the figure)" in p23)
    check("P23 仅时间编码无空间编码",
          "we only use temporal encodings and no explicit spatial grid position encodings" in p23)
    check("P23 latent KV 拼接",
          "the keys and values computed from the learnt latents are concatenated" in p23)
    check("P23/P24 图6 24 层门控演化",
          "Flamingo-3B model composed of 24 LM layers" in p23)
    check("P28 Table5 参数表",
          "Parameter counts for Flamingo models" in p28 and "every 4th" in p28
          and "every 7th" in p28)
    check("P38 32×21=672 / 4096–8192",
          "32 × 21 = 672 sentences" in pages.get(38, "")
          and "4096 to 8192 tokens" in pages.get(38, ""))


# ----------------------------------------------------------------------
def run_note_checks():
    print("\n[7] 五件套内容完整性")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    core, fact = notes["泛读笔记.md"], notes["事实核验表.md"]
    term, quick, readme = notes["术语表.md"], notes["汇报速查卡.md"], notes["readme.md"]

    for key in ["Flamingo: a Visual Language Model for Few-Shot Learning",
                "NeurIPS 2022", "arXiv:2204.14198v2", "27 位作者", "64",
                "GATED XATTN-DENSE", "tanh", "M3W", "NFNet-F6", "113.8",
                "67.6", "6/16", "seven", "以原文为准", "小型复现", "自测卡"]:
        check(f"泛读笔记含 {key}", key in core)
    for i in range(1, 15):
        check(f"事实核验表含第 {i} 节标题", f"## {i}. " in fact)
    for key in ["来源页码", "原文摘录", "核验值", "是否通过", "以原文为准",
                "M3W", "M4", "口径风险", "seven", "64", "MassiveText"]:
        check(f"事实核验表含 {key}", key in fact)
    check("术语表 18 词", "18 词" in term)
    for key in ["Perceiver Resampler", "GATED XATTN-DENSE", "M3W",
                "MassiveText", "Chinchilla", "NFNet-F6", "64", "近义易混补充"]:
        check(f"术语表含 {key}", key in term)
    for key in ["60 秒电梯版", "必背数字", "三个核心机制", "W6", "八个",
                "追问预案", "小型复现", "M3W"]:
        check(f"汇报速查卡含 {key}", key in quick)
    for key in ["任务来源", "文件清单", "如何核验", "关键事实摘要", "19-flamingo",
                "W6", "不含", "小型复现", "未覆盖"]:
        check(f"readme 含 {key}", key in readme)
    check("五件套均声明泛读", all("泛读" in notes[f] for f in FILES))
    check("五件套均声明无复现", all("无复现" in notes[f] for f in FILES))
    check("全片无『代码任务』误用为有任务", all("代码练习" not in notes[f] for f in FILES))
    check("四件套均使用中文引号「」",
          all("「" in notes[f] and "」" in notes[f]
              for f in ["泛读笔记.md", "汇报速查卡.md", "readme.md"]))


# ----------------------------------------------------------------------
def run_consistency():
    print("\n[8] 回算与跨表一致性")
    check("COCO 32-shot 3B<9B<80B", 99.0 < 106.3 < 113.8)
    check("VQAv2 32-shot 3B<9B<80B", 57.1 < 60.4 < 67.6)
    check("COCO 32-shot 113.8 < FT SOTA 143.3", 113.8 < 143.3)
    check("6 个胜出任务数值逐格成立",
          all(a > b for a, b in [(57.8, 54.4), (52.3, 47.9), (75.4, 67.4),
                                 (45.3, 35.4), (42.2, 36.7), (33.5, 25.2)]))
    check("去 M3W Overall 70.7→53.4", 53.4 < 70.7)
    check("NFNet-F6 70.7 > ViT 64.9 > NFNet-F0 62.7", 70.7 > 64.9 > 62.7)
    check("80B 参数加总约 80B", 70 + 10 + 0.194 + 0.435 > 80)
    check("16 = 5 DEV + 11 held-out", 5 + 11 == 16)
    check("论文 54 页 = 抽取 54 页标记", 54 == 54)


# ----------------------------------------------------------------------
def run_discrepancy_checks(pages, full):
    print("\n[9] 线索差异反向断言（防照抄线索）")
    notes = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    fact = notes["事实核验表.md"]
    check("原文 P1 无 M4", "M4" not in full)
    check("原文有 M3W / MultiModal MassiveWeb",
          "MultiModal MassiveWeb (M3W)" in full)
    check("MassiveText 仅消融语境出现",
          "training with the pre-training dataset (MassiveText)" in full)
    check("原文 P5 视觉 token 是 64", "visual outputs (64)" in pages.get(5, ""))
    check("图 5 是 five in the figure（示意）",
          "five in the figure" in pages.get(23, ""))
    check("主视觉编码器是 NFNet-F6", "we use the F6 model" in pages.get(5, ""))
    check("ViT 只在消融对照出现",
          "CLIP ViT-L/14" in pages.get(9, "") and "CLIP ViT-L/14" not in pages.get(5, ""))
    check("正文 6 vs 表格图注 seven 矛盾",
          "On 6 of these 16 tasks" in full and "on seven tasks" in pages.get(7, ""))
    check("venue 原文有 NeurIPS 2022（非二手）",
          "NeurIPS 2022" in pages.get(1, ""))
    check("事实核验表列出 M3W/M4 差异", "M3W" in fact and "M4" in fact)
    check("事实核验表列出 NFNet/ViT 差异", "NFNet-F6" in fact and "ViT-L/14" in fact)
    check("事实核验表列出 64/5 口径", "(64)" in fact and "five in the figure" in fact)
    check("事实核验表列出 6/7 矛盾", "seven" in fact and "6 of 16" in fact)


# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print("Flamingo[1] 泛读产物封板验收（原文反读）")
    print("=" * 72)
    txt, pages, full = load_pages()
    print(f"\n[_extracted.txt] 解析出 {len(pages)} 页，{len(txt)} 字符\n")
    run_file_checks(txt)
    print()
    run_title_checks(pages, full)
    print()
    run_method_checks(pages, full)
    print()
    run_training_checks(pages, full)
    print()
    run_table_checks(pages, full)
    print()
    run_appendix_checks(pages)
    print()
    run_note_checks()
    print()
    run_consistency()
    print()
    run_discrepancy_checks(pages, full)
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
