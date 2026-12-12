# 19-flamingo · 目录清单与说明

> **论文**：Jean-Baptiste Alayrac et al.（27 位作者，DeepMind）*Flamingo: a Visual Language Model for Few-Shot Learning*。**arXiv:2204.14198v2 [cs.CV]，15 Nov 2022；P1 页脚原文自标 NeurIPS 2022（36th Conference on Neural Information Processing Systems）**
> **任务来源**：手册编号 [1]，W6 本周**泛读**（无 `*` 复现标记，无配套代码任务）。
> **完成日期**：2026-12-12
> **口径**：泛读篇四部分为「问题 / 方法 / 创新点 / 结果」；全片统一用「小型复现」表述，Flamingo 本身无复现内容。本周无代码任务。

## 文件清单（共 8 个，PDF 与抽取文本已就位、未覆盖）

| 文件 | 说明 | 状态 |
|---|---|---|
| `泛读笔记.md` | 主笔记：一句话定位 / 论文理解 / 核心方法与架构 / 实验与结果（Table 1–3 逐格标页码）/ 创新点 / 局限 / 复盘 / 自测卡 / 产出索引 | ✅ |
| `事实核验表.md` | 逐条数字 → 页码 + 原文摘录 + 核验值 + 是否通过；14 节，含线索 3 处不符、4 处口径风险、1 处原文内部矛盾 | ✅ |
| `术语表.md` | 18 个核心术语速查（术语 + 准确定义 + 白话解释）＋ 近义易混补充 | ✅ |
| `汇报速查卡.md` | 问题 / 方法 / 创新点 / 结果四部分 / 60 秒电梯版 / 12 个必背数字 / 三机制 / 8 个坑 / 接口 / 追问预案 | ✅ |
| `verify_flamingo.py` | 从 `_extracted.txt` 按页反读数字的校验脚本（原文存在性 + 表格逐格 + headline + 8 文件完整性 + 口径断言） | ✅ |
| `flamingo_2204.14198.pdf` | 原文（arXiv:2204.14198v2，54 页，31,579,390 B ≈ 30.1 MB） | ✅ 已归档 |
| `_extracted.txt` | 原文全文文本抽取（188,153 字符，194,956 B；`===== PAGE N =====` 分页标记 54 页），核数依据 | ✅ |

## 如何核验

1. 在 `papers/19-flamingo/` 下运行：`C:/Users/17717/.workbuddy/binaries/python/envs/default/Scripts/python.exe verify_flamingo.py`
2. 脚本按 `===== PAGE N =====` 切页，逐条断言题名 / 版本 / 摘要 / 机制 / Table 1–3 / 关键数字与口径，并输出 PASS/FAIL 统计；**全部通过才算封板**，全过返回 0。
3. 人工复核入口：`事实核验表.md` 每行的「来源页码 + 原文摘录 + 核验值」，可在 `_extracted.txt` 对应页直接搜到摘录（注意抽取文本含 `ﬁ`/`ﬂ` 连字，脚本已归一化）。
4. 线索差异复核：`事实核验表.md` §13 列出 3 处任务线索与原文不符之处，已一律以原文为准；引用题名 / 数据集 / 视觉编码器 / 任务数前先看该节。

## 关键事实摘要（均已回原文核验）

- **题名 / 版本 / venue**：*Flamingo: a Visual Language Model for Few-Shot Learning*；arXiv:2204.14198**v2** [cs.CV]，15 Nov 2022；**NeurIPS 2022**（P1 页脚原文）。27 位作者，DeepMind。
- **核心思想**：冻结预训练视觉塔（NFNet-F6）与语言塔（Chinchilla），只训桥接模块；Perceiver Resampler 把视觉特征压成**固定 64 token**；GATED XATTN-DENSE 用 `tanh(α)`（α 初值 0）门控交叉注意力注入冻结 LM；图文/视频交错序列做 few-shot in-context learning（P4–P6）。
- **数据**：**M3W**（约 4300 万网页，交错图文）+ ALIGN（18 亿）+ LTIP（3.12 亿）+ VTP（2700 万视频）；λ=1.0/0.2/0.2/0.03（P6、P29）。**不是 M4**。
- **模型**：Chinchilla 1.4B/7B/70B → Flamingo-3B/9B/80B；Resampler 194M、视觉编码器 435M 固定；80B 新增 cross-attn 10B、每 7 层插一次；1536 TPUv4 × 15 天（P28–P29）。
- **Table 1（P7）**：Flamingo-80B COCO 32-shot **113.8**（4-shot 103.2 / 0-shot 84.3）、VQAv2 32-shot **67.6**（4-shot 63.1 / 0-shot 56.3）；16 任务、6/16 以 32-shot 超过微调 SOTA（OKVQA / MSVDQA / Flick30K / iVQA / STAR / NextQA）。
- **Table 2（P8）**：9 个 few-shot 未达 SOTA 任务微调，**5 个**刷新 SOTA（VQAv2 / VATEX / VizWiz / MSRVTTQA / HatefulMemes）。
- **Table 3（P8–P9）**：baseline Overall 70.7；去 M3W 掉到 53.4（>17%）；去门控掉 4.2%；CLIP ViT-L/14 低 5.8%；NFNet-F0 低 8.0%；LM 微调掉 8.0%、随机初始化掉 12.9%。
- **局限（P10、P38）**：继承 LM 幻觉/长序列差/样本效率低；分类落后对比模型；ICL 对示例敏感、推理算力随 shots 线性增长；LM 训练长度 2048，VisDial 只报 16 shots。

## 口径提醒（三处必须说对）

1. **M3W ≠ M4 / MassiveText**：原文数据集是 M3W（MultiModal MassiveWeb）；MassiveText 是 Chinchilla 预训练语料，仅在消融对比中出现（P6、P9–P10）。
2. **NFNet-F6，不是 ViT 变体**：CLIP ViT-L/14 只是消融对照且低 5.8%（P5、P9）。
3. **64 视觉 token，不是 5**：图 5 的 5 个 latent 仅为示意；训练每序列 5 图、M3W 采样 N=5 图是另外两个「5」（P5、P6、P23）。补充：超过微调 SOTA 是 **6** 个任务，Table 1 图注的 seven 是原文内部矛盾（P3–P4、P7）。

## 说明与边界

- **本篇为泛读**，无 `*` 复现标记，**不含**复现代码 / `results.md` / `train.log` / 结果图；四部分中「代码理解 / 小型复现」两节改为「方法 / 核心方法」「结果 / 实验与结果」。本周无代码任务。
- **目录编号**：按仓库顺延取 **19**；这是仓库顺序号，不是手册篇序（手册 [1] 是篇序）。未修改其它目录。
- **版本**：所有数字以本目录 `flamingo_2204.14198.pdf`（arXiv v2，54 页）为准；PDF 正文 P1–P10 + 参考文献 + 附录至 P54，本地已含全部附录，未另找外部补充材料。
- **修改范围**：仅新建 `papers/19-flamingo/` 下的 6 个文件；PDF 与 `_extracted.txt` 未覆盖，未修改 `papers/` 下其它任何目录。
