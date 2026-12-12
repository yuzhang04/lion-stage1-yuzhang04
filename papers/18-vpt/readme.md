# 18-vpt · 目录清单与说明

> **论文**：Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan, Ser-Nam Lim. *Visual Prompt Tuning*. Cornell University / Meta AI / University of Copenhagen. **arXiv:2203.12119v2 [cs.CV]**（2022-07-20；本地 PDF 页眉自标此版本）。题名页**无会议 venue**，「ECCV 2022」为二手信息。
> **任务来源**：W6 精读 VPT[8]*（带 `*` 为建议复现标记），按仓库顺延取目录编号 `18-vpt`；对应代码任务 `code-tasks/09-vpt/` **尚未实现**。
> **任务类型**：精读（手册 [8]*，**带 `*` 建议复现标记**；手册 §3.2 第 4 项「大模型微调」）。
> **排期**：`学习计划_v6_修订版` **W6（本周）**；代码任务 09-vpt **计划 / 待做**，不在本档案回填任何复现指标。本次按用户指令于 **2026-12-12** 完成归档。
> **完成日期**：2026-12-12

## 文件清单

| 文件 | 说明 | 状态 |
|---|---|---|
| `精读笔记.md` | 主笔记：元信息 / 五段式与四部分对应表 / 论文理解 / 核心方法与架构（VPT-shallow & deep + 训练配置）/ 实验与结果（Table 1–5、Fig 3–15、Table 9–12 逐表带页码）/ 创新点 / 局限 / 代码理解（待做）/ 复盘 / 一句话总结 / 自测卡 20 题（35.9 KB） | ✅ |
| `事实核验表.md` | 逐数字 → 原文页码 + 原文摘录 + 核验值 + 是否通过；9 节，含 4 处线索纠正、6 处口径风险、12 组回算与交叉一致性 | ✅ |
| `术语表.md` | 14 个核心术语（VPT / soft prompt / VPT-shallow / VPT-deep / frozen backbone / VTAB-1k / linear probe 等）＋ 12 条近义易混补充 | ✅ |
| `汇报速查卡.md` | 60 秒电梯版 / 问题·方法·创新点·结果四部分 / 12 个必背数字 / 代码任务待做口径 / 5 个坑 / 接口 / 追问预案 | ✅ |
| `verify_vpt.py` | 从 `_extracted.txt` 按页反读数字的校验脚本（8 文件存在性 + 逐页关键数字 + 表格逐格 + headline 回算 + 口径反向断言 + 六件套完整性） | ✅ |
| `vpt_2203.12119.pdf` | 原文（arXiv:2203.12119v2，35 页，3,619,567 字节） | ✅ 已归档（未覆盖） |
| `_extracted.txt` | 原文全文文本抽取（93,536 字符，分页标记 `===== PAGE N =====`，P1–P35），核数依据 | ✅ 已归档（未覆盖） |
| （计划）`../../code-tasks/09-vpt/` | **尚未实现 / 待做**：计划 10 个 soft prompt token、冻结 backbone、只训 prompt+head；无任何复现数字 | ⏳ 待做 |

## 关键数字速查（均已回原文核验）

- **题目/版本**：Visual Prompt Tuning；**arXiv:2203.12119v2 [cs.CV], 20 Jul 2022**（P1）；代码 github.com/kmnp/vpt。
- **核心思想**：冻结 backbone，在输入 embedding 后拼 p 个可学习 prompt token，只训 prompt + linear head；序列 `[x_i, Z_i, E_i] ∈ R^{(1+p+m)×d}`（P2、P5）。
- **两个变体**（P5）：VPT-shallow 仅 L1，额外 `p×d`；VPT-deep 每层，额外 `N×p×d`。p=50、d=768、ViT-Base 86M（表 85.8M）时分别为 **0.038M≈0.04M（0.04%）** 与 **0.46M（0.53%）**；摘要口径 **<1%**。
- **任务**：FGVC 5 + VTAB-1k 19（Natural 7 / Specialized 4 / Structured 8）= **24**；VTAB 每任务 1000 样本、800-200 split、3 次平均（P6–P7）。
- **主结果**（Table 1，P7）：VPT-deep **89.11 / 78.48 / 82.43 / 54.98**（FGVC / Natural / Specialized / Structured），VPT-shallow 84.62 / 76.81 / 79.66 / 46.98；Full 88.54 / 75.88 / 83.36 / 47.64。
- **胜场与参数**：**20/24** 超过 Full（VTAB 16/19、FGVC 4/5）；总参数 **Full 24.02× vs VPT-deep 1.18×**（P2、P7）。
- **消融**：Prepend 优于 Add/pixel（Fig 5，P10）；早层 prompt 更重要、ViT-B 12 层（Fig 7，P11）；random 初始化最好（Fig 13，P21）；含 prompt 的池化最多掉 8 点（Fig 8，P11）。
- **扩展**：Swin-B 86.7M（Table 2，P9）；ADE20K 15M vs 64M（Table 3，P13）；ConvNeXt-B 87.6M 上 8/19 胜 Full、ResNet-50 23.5M 无赢家（Table 5，P14）。
- **统计与成本**：Wilcoxon 对 8 方法全 p<0.05、Welch 对 Full 11/19 显著（P22–P23）；Table 12（P25）Full 测试 69.7 ms/0.87 GB vs VPT-deep p=200 140.8 ms/1.85 GB。

## 四条必须带上的口径提醒（与 `事实核验表.md` §8 对应）

1. **20/24，不是 19/24**：原文 "20 out of 24" 出现 5 处（P2、P7、P18、P26），"19 out of 24" **0 命中**；VTAB 子集是 16/19。
2. **没有 23.2M**：全文 "23.2" **0 命中**；正确数字是 ViT-B/16 85.8M（表）/ 86M（正文）、prompt 0.038M≈0.04M 与 0.46M、Full 24.02×；23.5M 是 ResNet-50（Table 5）。
3. **没有「Wang et al 2019 对比」**：Table 1 基线为 Full/Linear/Partial/Mlp/Sidetune/Bias/Adapter；P3 的 Wang 等 2019 是 SuperGLUE 引文（ref 76），只作 LM 举例。
4. **venue 与复现**：P1 题名页无 ECCV 字样，「ECCV 2022」为二手信息；`code-tasks/09-vpt/` **尚未实现**，按「计划/待做」口径，不写 PASS、不报指标。

> 另有 6 处口径风险（85.8M vs 86M、Total params 24 任务总量、括号为胜场数而非准确率、Fig 5/8/11/12/13 OCR 配对歧义、VTAB 7/4/8 组顺序、1.18× vs <1%）见 `事实核验表.md` §8。

## 如何核验

在本目录运行：

```bash
C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_vpt.py
```

脚本逐条检查：**8 个归档文件存在且非空**（PDF/`_extracted.txt` 只读不覆盖）→ 35 页 `===== PAGE N =====` 标记连续 → P1 题名/作者/版本/摘要 headline → P4–P5 方法与 prompt 参数数字 → P6–P9 Table 1/2 逐格 → P10–P14 消融与扩展任务数字 → P15–P25 附录关键数字 → headline 回算（20/24、0.038M/0.46M、2×/4× 等）→ **口径反向断言**（20/24 而非 19/24、23.2M 不得出现、09-vpt 按待做口径、不出现 ECCV 作为原文事实）→ 六件套章节完整性。输出 `X passed, Y failed`；全部通过返回 0。

## 复现说明与边界

- **本篇带 `*` 建议复现标记**，但对应代码任务 `code-tasks/09-vpt/` **尚未实现**；档案所有复现相关表述统一为「**计划 / 待做**」。
- **完整复现的门槛**：需要真实 ImageNet-21k 预训练 ViT 权重与 NVIDIA A100-40GB 量级算力（附录 A，P15），本机不具备条件；论文 headline（89.11/78.48/82.43/54.98 等）无法在此环境复现。
- **计划中的小型复现**：10 个 soft prompt token 拼在输入 embedding 前、冻结 backbone、只训 prompt + linear head；拟验证形状链、梯度归属（backbone 无梯度、prompt/head 有梯度）与 trainable/total <1%；拟产出 `vpt.py` / `metrics.json` / `results.md` / `verify_09_vpt.py`，实现后再回填本档案。**计划不是结果**。
- **目录编号**：按仓库顺序号顺延取 **18**（现有最大为 `14-diffusion-toy` 等）；这是仓库顺序号，不是手册篇序。
- **文件不覆盖**：本次归档前 `18-vpt/` 仅有 `vpt_2203.12119.pdf` 与 `_extracted.txt`，二者**只读、未覆盖、未修改**；其余 6 个文件为新建。
- **版本**：所有数字以本目录 `vpt_2203.12119.pdf`（v2）为准；原文 P1 题名页**未写发表 venue**，「ECCV 2022」为二手信息，不作为原文事实。
