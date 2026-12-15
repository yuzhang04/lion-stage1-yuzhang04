# -*- coding: utf-8 -*-
"""verify_attn_complexity.py —— 15-attn-complexity 反读校验：重跑主脚本 + metrics 断言 + 论文口径原文反读。"""
import os
import json
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ATTN_TXT = os.path.join(REPO, "papers", "04-attention", "_extracted.txt")
VPT_TXT = os.path.join(REPO, "papers", "18-vpt", "_extracted.txt")
PATCH_ABL = os.path.join(REPO, "papers", "05-vit", "patch_ablation.md")

passed, failed = 0, 0


def ck(name, ok, detail=""):
    global passed, failed
    tag = "OK  " if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" | {detail}" if detail else ""))
    passed += int(ok)
    failed += int(not ok)


# 1) 重跑主脚本
r = subprocess.run([PY, os.path.join(HERE, "attn_complexity.py")],
                   capture_output=True, text=True, timeout=300)
ck("主脚本重跑成功", r.returncode == 0, (r.stderr or "")[-300:] if r.returncode else "")

# 2) metrics.json 断言
m = json.load(open(os.path.join(HERE, "metrics.json"), encoding="utf-8"))
ck("pass=True", m["pass"] is True)
ck("论文题名", m["paper"]["title"] == "Attention Is All You Need")
ck("arXiv 1706.03762", m["paper"]["arxiv"] == "1706.03762")
ck("Table1 self-attn O(n2 d)", "O(n2 · d)" in m["paper"]["table1"]["self_attention"])
ck("Table1 restricted O(r n d)", "O(r · n · d)" in m["paper"]["table1"]["self_attention_restricted"])
ck("FLOPs 指数 n = 2.000（严格 O(n^2)）", abs(m["fit_flops_exponent_n"] - 2.0) < 1e-6,
   f"{m['fit_flops_exponent_n']}")
ck("FLOPs 指数 d = 1.000（严格 O(d)）", abs(m["fit_flops_exponent_d"] - 1.0) < 1e-6,
   f"{m['fit_flops_exponent_d']}")
ck("墙钟 n 超线性（参考证据）", m["wall_n_superlinear"] is True,
   f"time~n^{m['fit_time_exponent_n']}")
ck("墙钟 d 正相关（参考证据）", m["wall_d_positive"] is True,
   f"time~d^{m['fit_time_exponent_d']}")
ck("ViT 197/17 FLOPs 比 = (197/17)^2",
   abs(m["vit_flops_ratio_197_over_17"] - (197 / 17) ** 2) < 1e-3,
   f"{m['vit_flops_ratio_197_over_17']}")
ck("受限注意力降本（<20%）", m["restricted"]["fraction"] < 0.2,
   f"{m['restricted']['fraction']:.2%}")
ck("耗时 ≤600s（计划限时 10min）", m["wall_seconds"] <= 600, f"{m['wall_seconds']}s")
ks = [s["seq"] for s in m["vit_sequences"]]
ck("三种 ViT 序列长 17/65/197", ks == [17, 65, 197], str(ks))
ck("源码锚点全通过", all(m["source_anchors"].values()), str(m["source_anchors"]))

# 3) 产物文件齐全
for f in ["attn_complexity.py", "verify_attn_complexity.py", "metrics.json", "train.log",
          "results.md", "readme.md", "attn_scaling.png"]:
    ck(f"文件存在 {f}", os.path.isfile(os.path.join(HERE, f)))

# 4) train.log 反读
logtxt = open(os.path.join(HERE, "train.log"), encoding="utf-8").read()
ck("log 含 Table1 O(n2 d) 口径", "O(n2 · d)" in logtxt)
ck("log 含 FLOPs 严格判据", "FLOPs解析指数" in logtxt)
ck("log 含墙钟噪声说明", "噪声" in logtxt or "BLAS" in logtxt)
ck("log 含 ViT 196 patch 口径", "196" in logtxt)
ck("log 含 PASS 结论", "PASS" in logtxt)

# 5) 论文口径从原文抽取文本反读
if os.path.isfile(ATTN_TXT):
    src = open(ATTN_TXT, encoding="utf-8").read()
    ck("原文含 Self-Attention O(n2 · d)", "O(n2 · d)" in src)
    ck("原文含 restricted O(r · n · d)", "O(r · n · d)" in src)
    ck("原文含 Recurrent O(n · d2)", "O(n · d2)" in src)
    ck("原文含 Table1 复杂度表头", "Complexity per Layer" in src)
else:
    ck("Attention 原文提取文本存在", False, ATTN_TXT)
if os.path.isfile(VPT_TXT):
    src2 = open(VPT_TXT, encoding="utf-8").read()
    ck("VPT 原文含 ViT: 196", "ViT: 196" in src2)
else:
    ck("VPT 原文提取文本存在", False, VPT_TXT)
if os.path.isfile(PATCH_ABL):
    src3 = open(PATCH_ABL, encoding="utf-8").read()
    ck("05-vit patch 消融含 16/64 序列长", "16" in src3 and "64" in src3)
else:
    ck("05-vit patch_ablation.md 存在", False, PATCH_ABL)

print(f"\n===== verify_attn_complexity.py: {passed} passed, {failed} failed =====")
sys.exit(1 if failed else 0)
