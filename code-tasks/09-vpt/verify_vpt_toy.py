# -*- coding: utf-8 -*-
"""verify_vpt_toy.py —— 09-vpt 反读校验：重跑主脚本 + metrics 断言 + 论文口径原文反读。"""
import os
import json
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe"
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
VPT_TXT = os.path.join(REPO, "papers", "18-vpt", "_extracted.txt")

passed, failed = 0, 0


def ck(name, ok, detail=""):
    global passed, failed
    tag = "OK  " if ok else "FAIL"
    print(f"[{'OK  ' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    passed += int(ok)
    failed += int(not ok)


# 1) 重跑主脚本（封板口径：verify 可独立复现）
r = subprocess.run([PY, os.path.join(HERE, "vpt_toy.py")],
                   capture_output=True, text=True, timeout=600)
ck("主脚本重跑成功", r.returncode == 0, (r.stderr or "")[-300:] if r.returncode else "")

# 2) metrics.json 断言
m = json.load(open(os.path.join(HERE, "metrics.json"), encoding="utf-8"))
ck("pass=True", m["pass"] is True)
ck("论文题名", m["paper"]["title"] == "Visual Prompt Tuning")
ck("arXiv 2203.12119v2", m["paper"]["arxiv"] == "2203.12119v2")
ck("p=10 在论文候选集合",
   m["paper"]["p"] in m["paper"]["prompt_len_candidates"]
   and m["paper"]["prompt_len_candidates"] == [1, 5, 10, 50, 100, 200],
   str(m["paper"]["prompt_len_candidates"]))
ck("backbone 冻结口径", m["paper"]["backbone_frozen"] is True)
ck("ViT patch token=196", m["paper"]["vit_patch_tokens"] == 196)
ck("20/24 胜场口径", "20 out of 24" in m["paper"]["wins"])
ck("可训参数效率 <5%（论文 <1% 趋势）", m["prompt_ratio"] < 0.05, f"{m['prompt_ratio']:.4%}")
ck("eff_ok=True", m["eff_ok"] is True)
ck("VPT-deep >= Full（论文 headline）", m["beat_full"] is True,
   f"deep={m['groups']['vpt_deep']['test_acc']} full={m['groups']['full']['test_acc']}")
ck("四组齐全", set(m["groups"]) == {"linear", "vpt_shallow", "vpt_deep", "full"})
ck("可训参数量级: linear < shallow < deep << full",
   m["groups"]["linear"]["trainable"] < m["groups"]["vpt_shallow"]["trainable"]
   < m["groups"]["vpt_deep"]["trainable"] << m["groups"]["full"]["trainable"],
   f"{m['groups']['linear']['trainable']}/{m['groups']['vpt_shallow']['trainable']}/"
   f"{m['groups']['vpt_deep']['trainable']}/{m['groups']['full']['trainable']}")
ck("耗时 ≤1200s（计划限时 20min）", m["wall_seconds"] <= 1200, f"{m['wall_seconds']}s")

# 3) 产物文件齐全
for f in ["vpt_toy.py", "verify_vpt_toy.py", "metrics.json", "train.log", "results.md",
          "readme.md", "vpt_curve.png", "vpt_train_curve.png"]:
    ck(f"文件存在 {f}", os.path.isfile(os.path.join(HERE, f)))

# 4) train.log 反读
logtxt = open(os.path.join(HERE, "train.log"), encoding="utf-8").read()
ck("log 含 backbone 冻结口径", "backbone_frozen=True" in logtxt)
ck("log 含 p=10 候选集合", "[1, 5, 10, 50, 100, 200]" in logtxt)
ck("log 含四组对照", all(g in logtxt for g in ["linear", "vpt_shallow", "vpt_deep", "full"]))
ck("log 含 linear 占优观察项说明", "观察项" in logtxt and "linear probe 占优" in logtxt)
ck("log 含 PASS 结论", "PASS" in logtxt)

# 5) 论文口径从原文提取文本反读
if os.path.isfile(VPT_TXT):
    src = open(VPT_TXT, encoding="utf-8").read()
    ck("原文含 20 out of 24", "20 out of 24" in src)
    ck("原文含 less than 1%", "less than 1%" in src)
    ck("原文含 backbone kept frozen", "kept frozen" in src)
    ck("原文含 prompt 长度候选 {1, 5, 10, 50, 100, 200}",
       "{1, 5, 10, 50, 100, 200}" in src)
    ck("原文含 ViT: 196 patch token", "ViT: 196" in src)
else:
    ck("VPT 原文提取文本存在", False, VPT_TXT)

print(f"\n===== verify_vpt_toy.py: {passed} passed, {failed} failed =====")
sys.exit(1 if failed else 0)
