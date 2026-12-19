# The Annotated Transformer：逐行实现与深度解析（中文融合版）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VitalyAnkh/annotated-transformer-zh/blob/main/AnnotatedTransformer.ipynb)
[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-transformer.vitalyr.com-8b1e24)](https://transformer.vitalyr.com/)
[![CI Checks](https://github.com/VitalyAnkh/annotated-transformer-zh/actions/workflows/checks.yml/badge.svg)](https://github.com/VitalyAnkh/annotated-transformer-zh/actions/workflows/checks.yml)

本项目是 Transformer 原论文 [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762)（Vaswani et al., 2017）的中文逐行代码导读与深度解析版，可直接运行在现代 **PyTorch 2.x** 和当前 **Google Colab** 环境上。

- **在线阅读（主站）**：<https://transformer.vitalyr.com/>
- **在线阅读（GitHub Pages 镜像）**：<https://vitalyankh.github.io/annotated-transformer-zh/>
- **在 Google Colab 中直接运行**：[打开 `AnnotatedTransformer.ipynb`](https://colab.research.google.com/github/VitalyAnkh/annotated-transformer-zh/blob/main/AnnotatedTransformer.ipynb)

<p align="center">
  <img src="images/aiayn.png" alt="Transformer 模型架构" width="520" />
</p>

---

## 内容结构：三层讲解合为一篇

这份文档把两篇经典的 Transformer 代码教程整合到了同一份可运行的中文指南里，并在排版上区分出三个层次（网页端采用 Tufte 古典书刻版式：正文宋体、批注楷体、西文 ET Book 衬线）：

1. **原论文正文**（Vaswani et al., 2017）：保留原论文的核心讲解与公式，按写代码的先后顺序重新编排。
2. **Harvard NLP 代码批注**（Sasha Rush 2018 初版；Austin Huang 等人 2022 修订版）：以左侧竖线夹注的形式穿插在各个 PyTorch 类和函数之间，用大约 400 行代码搭出完整的编码器-解码器模型、训练循环与贪心解码。
3. **pi-tau 设计原因与公式推导**（整理自 [*An Even More Annotated Transformer*](https://pi-tau.github.io/posts/transformer/)）：在关键模块后面加上「**§ 深入解析**」专题栏和 7 张原理配图，把原论文一笔带过的设计细节直接讲透：
   - **残差连接与 Pre-LN / Post-LN**：残差支路除了传梯度，为什么还能防止底层的位置编码被注意力加权冲淡；为什么代码改用了 Pre-LN，以及为什么堆叠末尾还要再补一层 `LayerNorm`。
   - **Q、K、V 低秩分解与软键值查找**：为什么不直接学一个方阵 $W$ 而要拆成 $Q K^T$；缩放因子 $\sqrt{d_k}$ 怎么跟 `LayerNorm` 和 Xavier 初始化配合防止 softmax 梯度消失；为什么官方代码要对注意力权重直接做 dropout。
   - **三处权重共享与 $\sqrt{d_{\text{model}}}$ 缩放**：源/目标端共用 embedding 矩阵为什么依赖 BPE 子词重叠率；同一个权重矩阵既做查表又做末尾输出层时，为什么两边对初始化方差的要求互相矛盾，必须乘上 $\sqrt{d_{\text{model}}}$ 把词向量尺度拉回来。
   - **训练与批次采样细节**：Teacher Forcing 下为什么解码器输入和训练标签要错开一位；怎么按句子长度分桶采样（`BatchSampler` 把每条句子的平均 padding 数量从 15+ 降到约 3.6）；以及仅编码器（BERT / ViT）、仅解码器（GPT）与编码器-解码器三类架构的区别。

---

## Multi30k 数据集报错修复与 PyTorch 2.x 适配

如果直接拿 2022 年英文原版或早期中文翻译版到现在的 Python / Colab 环境里跑，一般会卡在两个报错上：

1. **Multi30k 测试集下载失败并报 `0x80` 解码错误**（详见 [`mcxiaoxiao/annotated-transformer-Chinese#1`](https://github.com/mcxiaoxiao/annotated-transformer-Chinese/issues/1)）：
   旧版 `torchtext.datasets.Multi30k` 里写死了谢菲尔德大学的测试集下载地址（`quest.dcs.shef.ac.uk`），那台服务器早已下线并返回异常数据，读取时就会抛出 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80 in position 37: invalid start byte`。
2. **`torchtext` 停更与旧版依赖无法安装**：
   原版 `requirements.txt` 锁死的 `torch==1.11.0+cu113`、`torchtext==0.12` 和 `torchdata==0.3.0` 在 Python 3.10–3.13、PyTorch 2.4+ 和现在的 Google Colab 上已经装不上了，而且 `torchtext` 官方也已停止维护。

### 本仓库的修复方案

- **去掉 `torchtext` 和 `torchdata` 依赖**：在单文件脚本和 Notebook 里直接内置了约 40 行纯 Python `Vocab` 与 `build_vocab_from_iterator` 兼容实现，不依赖任何额外外部 `.py` 文件，在 Colab 里打开就能直接跑。
- **改从 Multi30k 官方仓库下载语料**：自动从 [`multi30k/dataset`](https://github.com/multi30k/dataset) 官方仓库拉取 UTF-8 编码的 `train`、`valid` 和 `test_2016_flickr` 德英平行语料（`.gz`），缓存在本地 `.data/multi30k/`，三个切分都能正常读取。
- **修复原版代码的几处 bug**：包括 `average()` 误调用了不存在的 `m.params()`（改为 `m.parameters()`）、权重共享示例里的属性名不一致、注意力可视化函数的源/目标 token 下标错位，以及无 GPU 机器上的自动回退。

---

## 本地环境配置与运行

### 1. 安装依赖

建议使用 Python 3.10–3.12 虚拟环境（`pip` 或 `uv` 均可）：

```bash
pip install -r requirements.txt
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

或者直接跑：

```bash
make setup
```

### 2. 生成、运行 Notebook 与构建网页

本仓库用 [Jupytext](https://github.com/mwouts/jupytext)（`py:percent` 格式）维护单文件源码 [`the_annotated_transformer.py`](the_annotated_transformer.py)，方便用 Git 查看代码和文字改动；同时生成带完整运行输出和图表的 [`AnnotatedTransformer.ipynb`](AnnotatedTransformer.ipynb)，供 Google Colab 直接打开。

常用 `Makefile` 命令：

```bash
# 从 the_annotated_transformer.py 生成 AnnotatedTransformer.ipynb（不跑训练，自动替换 Colab 图片链接）
make notebook

# 从头执行全部代码单元（含合成复制任务、Multi30k 德英翻译训练与注意力可视化），写回 AnnotatedTransformer.ipynb
make execute

# 把执行完的 AnnotatedTransformer.ipynb 编译成静态网页 docs/index.html（含 KaTeX 公式与 Vega-Lite 交互图表）
make site
```

网页构建好之后，可以在本地起一个静态服务器预览：

```bash
python3 -m http.server 8000 --directory docs
```

然后在浏览器打开 `http://localhost:8000`，就能看到带章节目录、KaTeX 数学公式和 8 张交互式 Altair / Vega-Lite 图表的完整页面。

### 3. 代码格式化与语法检查

每次提交时 GitHub Actions（`checks.yml`）都会跑一遍 PEP 8 检查，本地可以用下面的命令提前验证：

```bash
# 用 black 按 79 字符行宽自动格式化代码
make black

# 用 flake8 检查语法与代码规范
make flake
```

---

## 仓库目录结构

```text
.
├── the_annotated_transformer.py   # Jupytext 单文件主源码（译文、批注、深入解析与全部 PyTorch 代码）
├── AnnotatedTransformer.ipynb     # 带完整运行输出与交互图表的 Jupyter Notebook（支持 Colab 直接打开）
├── images/                        # 原论文插图与 pi-tau 架构原理配图
├── web_template/                  # 静态网页构建脚本（build_site.py）、HTML 模板、样式表与自托管字体
├── docs/                          # GitHub Pages 部署目录（index.html、CNAME、图片与字体资源）
├── requirements.txt               # 适配 PyTorch 2.x 的精简依赖清单
└── Makefile                       # Notebook 生成、执行、网页构建与代码检查快捷命令
```

---

## 致谢与许可

- 原论文：Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (NeurIPS 2017).
- 代码与批注原著：Sasha Rush ([2018 初版](https://nlp.seas.harvard.edu/2018/04/03/attention.html))；Austin Huang, Suraj Subramanian, Jonathan Sum, Khalid Almubarak, Stella Biderman ([Harvard NLP 2022 修订版](https://github.com/harvardnlp/annotated-transformer/)).
- 深度解析与原理配图：[pi-tau](https://github.com/pi-tau/transformer) ([*An Even More Annotated Transformer*](https://pi-tau.github.io/posts/transformer/)).
- 开源许可：沿用上游仓库的 [MIT License](LICENSE)。
