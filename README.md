# The Annotated Transformer：逐行实现与深度解析（中文融合版）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VitalyAnkh/annotated-transformer-zh/blob/main/AnnotatedTransformer.ipynb)
[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-transformer.vitalyr.com-2563eb)](https://transformer.vitalyr.com/)
[![CI Checks](https://github.com/VitalyAnkh/annotated-transformer-zh/actions/workflows/checks.yml/badge.svg)](https://github.com/VitalyAnkh/annotated-transformer-zh/actions/workflows/checks.yml)

本项目是 Transformer 奠基论文 [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)（Vaswani et al., 2017）的中文逐行代码导读与深度解析版，全面适配现代 **PyTorch 2.x** 与当前 **Google Colab** 运行环境。

- **在线阅读（主站）**：<https://transformer.vitalyr.com/>
- **在线阅读（GitHub Pages 镜像）**：<https://vitalyankh.github.io/annotated-transformer-zh/>
- **在 Google Colab 中直接运行**：[打开 `AnnotatedTransformer.ipynb`](https://colab.research.google.com/github/VitalyAnkh/annotated-transformer-zh/blob/main/AnnotatedTransformer.ipynb)

<p align="center">
  <img src="images/aiayn.png" alt="Transformer 模型架构" width="520" />
</p>

---

## 版本特色：三层内容有机融合

本仓库并不是对单一英文博客的机械直译，而是将两篇广受好评的 Transformer 经典教程融合成同一份连贯、可运行的中文指南，并在排版上清晰区分三个层次：

1. **原论文正文**（Vaswani et al., 2017）：保留原论文的核心论述与公式脉络，按代码组装顺序重新编排。
2. **Harvard NLP 逐行实现批注**（Sasha Rush 初版；Austin Huang 等人 2022 修订版）：以引用块形式穿插在每个 PyTorch 类与函数之间，用约 400 行精炼代码搭出完整的编码器-解码器模型、训练循环与贪心解码。
3. **pi-tau 架构动机与数学推导**（融合自 [*An Even More Annotated Transformer*](https://pi-tau.github.io/posts/transformer/)）：在各关键模块后增设「**深入解析**」专题段落与 7 幅高清原理示意图，把原论文略去的底层逻辑讲透：
   - **残差连接与前置层归一化（Pre-LN vs. Post-LN）**：残差支路如何同时保障深层梯度回传与跨层位置信息留存；为什么代码采用 Pre-LN，以及为何堆叠末尾必须补上一层 `LayerNorm`。
   - **从线性投影到 QKV 低秩分解与软键值检索**：一步步推导不对称注意力打分矩阵 $W = QK^T$ 的低秩正则化意义，以及缩放因子 $\sqrt{d_k}$ 与 `LayerNorm`、Xavier 初始化之间的方差对应关系。
   - **三处权重共享的适用边界与方差冲突**：源/目标词嵌入与输出投影层共享权重的子词重叠前提，以及 $O(1)$ 嵌入初始化与 $O(1/\sqrt{d_{\text{model}}})$ 线性层初始化的尺度矛盾与 $\sqrt{d_{\text{model}}}$ 缩放由来。
   - **训练与批处理工程细节**：教师强制（Teacher Forcing）下解码器输入与目标错开一位的原因、按序列长度分桶采样（`BatchSampler` 将每条序列的平均填充词元从 15+ 降至约 3.6），以及仅编码器（BERT / ViT）、仅解码器（GPT）与编码器-解码器三类架构的对比。

---

## Multi30k 数据集损坏修复与 PyTorch 2.x 现代化适配

如果你直接运行原版 2022 年仓库或早期的中文翻译版本，在现代 Python / Colab 环境中通常会遇到两处阻断性报错：

1. **Multi30k 测试集下载失败与解码崩溃**（参见 [`mcxiaoxiao/annotated-transformer-Chinese#1`](https://github.com/mcxiaoxiao/annotated-transformer-Chinese/issues/1)）：
   旧版 `torchtext.datasets.Multi30k` 硬编码了谢菲尔德大学的测试集下载地址（`quest.dcs.shef.ac.uk`），该服务器早已下线并返回异常内容，导致读取时抛出 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 37: invalid start byte`。
2. **`torchtext` 与旧版依赖停止维护**：
   原版 `requirements.txt` 锁定的 `torch==1.11.0+cu113`、`torchtext==0.12` 与 `torchdata==0.3.0` 已无法在 Python 3.10–3.13、PyTorch 2.4+ 及当前 Google Colab 环境中安装；`torchtext` 官方也已停止更新。

### 本仓库的解决方式

- **彻底移除 `torchtext` 与 `torchdata` 依赖**：在单文件脚本与 Notebook 内直接内置约 40 行纯 Python `Vocab` 与 `build_vocab_from_iterator` 兼容实现，无需额外外部 `.py` 文件即可在 Colab 中独立运行。
- **直连 Multi30k 官方原始语料源**：自动从 [`multi30k/dataset`](https://github.com/multi30k/dataset) 官方仓库下载 UTF-8 编码的 `train`、`valid` 与 `test_2016_flickr` 德英平行语料（`.gz`），缓存至本地 `.data/multi30k/`，三个数据切分均可稳定加载。
- **修复上游代码缺陷**：修正了原版代码中 `average()` 误调不存在的 `m.params()`（应为 `m.parameters()`）、权重共享示例属性名不一致、注意力可视化函数词元下标错位，以及无 GPU 环境下的设备回退问题。

---

## 本地环境配置与运行

### 1. 安装依赖

推荐使用 Python 3.10–3.12 虚拟环境（支持 `pip` 或 `uv`）：

```bash
pip install -r requirements.txt
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

或者直接执行：

```bash
make setup
```

### 2. Jupytext 源码同步与 Notebook 构建

本仓库使用 [Jupytext](https://github.com/mwouts/jupytext)（`py:percent` 格式）维护单文件源码 [`the_annotated_transformer.py`](the_annotated_transformer.py)，便于通过 Git 清晰审阅每一处代码与译文改动，同时生成带完整输出与图表的 [`AnnotatedTransformer.ipynb`](AnnotatedTransformer.ipynb) 供 Google Colab 直接打开。

常用 `Makefile` 命令如下：

```bash
# 由 the_annotated_transformer.py 生成 AnnotatedTransformer.ipynb（不执行代码，自动转换 Colab 图片链接）
make notebook

# 完整运行全部代码单元（含合成复制任务、Multi30k 德英翻译训练与注意力可视化），输出至 AnnotatedTransformer.ipynb
make execute

# 将已执行的 AnnotatedTransformer.ipynb 构建为静态交互式网页 docs/index.html（含 KaTeX 公式与 Vega-Lite 交互图表）
make site
```

构建完成后，可在本地启动静态服务器预览网页效果：

```bash
python3 -m http.server 8000 --directory docs
```

随后在浏览器访问 `http://localhost:8000` 即可查看包含悬浮章节目录、KaTeX 数学公式及 8 张交互式 Altair / Vega-Lite 图表的完整页面。

### 3. 代码格式化与规范检查

仓库配置了 PEP 8 规范检查（GitHub Actions `checks.yml` 会在每次推送时自动验证）：

```bash
# 使用 black 按 79 字符行宽自动格式化代码
make black

# 使用 flake8 检查语法与代码规范
make flake
```

---

## 仓库目录结构

```text
.
├── the_annotated_transformer.py   # Jupytext 单文件主源码（译文、批注、深入解析与全部 PyTorch 实现）
├── AnnotatedTransformer.ipynb     # 包含完整运行输出与交互图表的 Jupyter Notebook（支持 Colab 直接打开）
├── images/                        # 原论文插图与 pi-tau 架构原理示意图
├── web_template/                  # 静态站点构建脚本（build_site.py）、HTML 模板与响应式样式表
├── docs/                          # GitHub Pages 部署产物（index.html、CNAME 与同步图片资源）
├── requirements.txt               # 适配现代 PyTorch 2.x 的精简依赖清单
└── Makefile                       # Notebook 生成、执行、网页构建与代码检查快捷命令
```

---

## 致谢与许可

- 原论文： Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (NeurIPS 2017).
- 代码与批注原著：Sasha Rush ([2018 初版](https://nlp.seas.harvard.edu/2018/04/03/attention.html))；Austin Huang, Suraj Subramanian, Jonathan Sum, Khalid Almubarak, Stella Biderman ([Harvard NLP 2022 修订版](https://github.com/harvardnlp/annotated-transformer/)).
- 深度解析与原理配图：[pi-tau](https://github.com/pi-tau/transformer) ([*An Even More Annotated Transformer*](https://pi-tau.github.io/posts/transformer/)).
- 开源许可：延续上游仓库的 [MIT License](LICENSE)。
