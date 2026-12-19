# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.13.0
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---
# %% [markdown] id="SX7UC-8jTsp7" tags=[]
#
# <center><h1>The Annotated Transformer：逐行实现与深度解析</h1></center>
#
#
# <center>
# <p><a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need
# </a></p>
# </center>
#
# <img src="images/aiayn.png" width="70%"/>
#
# * *2022 版原著：Austin Huang、Suraj Subramanian、Jonathan Sum、
#   Khalid Almubarak 与 Stella Biderman。*
# * *[初代原著（2018）][harvard-2018]：[Sasha Rush](http://rush-nlp.com/)。*
# * *架构深度解析融合：[An Even More Annotated Transformer][pitau-post]
#   （[pi-tau](https://github.com/pi-tau/transformer)，2023）。*
# * *中文融合与 PyTorch 2.x 现代化修订版（2026）。*
#
# 过去<s>一年</s>数年间，Transformer 一直是深度学习界关注的核心架构。
# 本文以逐行代码实现的形式，对原论文做了详尽批注与导读。为了契合代码展开的逻辑，
# 文中调整并精简了原论文的部分章节顺序，并在全程穿插实现批注。同时，本中文融合版有机融入了
# pi-tau 对各模块设计动机、数学推导与易被忽略的工程细节的深度拆解。本文档本身就是一份可直接运行的
# Jupyter Notebook，提供了一套完整可用的实现。原版英文代码见
# [harvardnlp/annotated-transformer][harvard-repo]，本中文融合版代码见
# [VitalyAnkh/annotated-transformer-zh][zh-repo]。
#
# [harvard-2018]: https://nlp.seas.harvard.edu/2018/04/03/attention.html
# [pitau-post]: https://pi-tau.github.io/posts/transformer/
# [harvard-repo]: https://github.com/harvardnlp/annotated-transformer/
# [zh-repo]: https://github.com/VitalyAnkh/annotated-transformer-zh


# %% [markdown] id="RSntDwKhTsp-"
# <h3>目录</h3>
# <ul>
# <li><a href="#准备工作">准备工作</a></li>
# <li><a href="#背景">背景</a></li>
# <li><a href="#第一部分模型架构">第一部分：模型架构</a></li>
# <li><a href="#模型架构">模型架构</a><ul>
# <li><a href="#编码器与解码器堆叠">编码器与解码器堆叠</a></li>
# <li><a href="#逐位置前馈网络">逐位置前馈网络</a></li>
# <li><a href="#词嵌入与-softmax">词嵌入与 Softmax</a></li>
# <li><a href="#位置编码">位置编码</a></li>
# <li><a href="#完整模型">完整模型</a></li>
# <li><a href="#推理测试">推理测试</a></li>
# </ul></li>
# <li><a href="#第二部分模型训练">第二部分：模型训练</a></li>
# <li><a href="#训练">训练</a><ul>
# <li><a href="#批处理与掩码">批处理与掩码</a></li>
# <li><a href="#训练循环">训练循环</a></li>
# <li><a href="#训练数据与批处理">训练数据与批处理</a></li>
# <li><a href="#硬件与训练耗时">硬件与训练耗时</a></li>
# <li><a href="#优化器">优化器</a></li>
# <li><a href="#正则化">正则化</a></li>
# </ul></li>
# <li><a href="#第一个示例">第一个示例</a><ul>
# <li><a href="#合成数据">合成数据</a></li>
# <li><a href="#损失计算">损失计算</a></li>
# <li><a href="#贪心解码">贪心解码</a></li>
# </ul></li>
# <li><a href="#第三部分真实世界示例">第三部分：真实世界示例</a><ul>
# <li><a href="#数据加载">数据加载</a></li>
# <li><a href="#迭代器">迭代器</a></li>
# <li><a href="#训练系统">训练系统</a></li>
# </ul></li>
# <li><a href="#附加组件bpe搜索与模型权重平均">附加组件：BPE、搜索与模型权重平均</a></li>
# <li><a href="#实验结果">实验结果</a><ul>
# <li><a href="#注意力可视化">注意力可视化</a></li>
# <li><a href="#编码器自注意力">编码器自注意力</a></li>
# <li><a href="#解码器自注意力">解码器自注意力</a></li>
# <li><a href="#解码器交叉注意力">解码器交叉注意力</a></li>
# </ul></li>
# <li><a href="#架构延伸仅编码器bert--vit仅解码器gpt与编码器-解码器">
# 架构延伸：仅编码器（BERT / ViT）、仅解码器（GPT）与编码器-解码器</a></li>
# <li><a href="#结语">结语</a></li>
# </ul>


# %% [markdown] id="BhmOhn9lTsp8"
# # 准备工作
#
# <a href="#背景">跳过准备工作</a>

# %% id="NwClcbH6Tsp8"
# # !pip install -r requirements.txt

# %% id="colab_install_cell"
# # 在 Google Colab 中运行时取消下方注释（适配现代 PyTorch 2.x 环境，无需已弃用的 torchtext）：
# # !pip install -q spacy altair GPUtil
# # !python -m spacy download de_core_news_sm
# # !python -m spacy download en_core_web_sm


# %% id="v1-1MX6oTsp9"
import os
from os.path import exists
from collections import Counter
import gzip
import random
import subprocess
import sys
import urllib.request
import torch
import torch.nn as nn
from torch.nn.functional import log_softmax, pad
from torch.nn.utils.rnn import pad_sequence
import math
import copy
import time
from torch.optim.lr_scheduler import LambdaLR
import pandas as pd
import altair as alt
from torch.utils.data import DataLoader
import spacy
import warnings
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    import GPUtil
except ImportError:
    GPUtil = None


# 设为 False 可跳过 Notebook 中的示例执行（例如仅做调试或语法检查时）
warnings.filterwarnings("ignore")
RUN_EXAMPLES = True


# %%
# 全文复用的辅助函数与占位优化器/调度器


def is_interactive_notebook():
    return __name__ == "__main__"


def show_example(fn, args=[]):
    if __name__ == "__main__" and RUN_EXAMPLES:
        return fn(*args)


def execute_example(fn, args=[]):
    if __name__ == "__main__" and RUN_EXAMPLES:
        fn(*args)


class DummyOptimizer(torch.optim.Optimizer):
    def __init__(self):
        self.param_groups = [{"lr": 0}]
        None

    def step(self):
        None

    def zero_grad(self, set_to_none=False):
        None


class DummyScheduler:
    def step(self):
        None


# %% [markdown] id="jx49WRyfTsp-"
# > **体例说明**：本文采用三层排版结构——普通正文段落全部直接译自 Vaswani
# > 等人的原论文；以引用块（`>`）排版的段落为哈佛 NLP 团队（Sasha Rush 等）的原版批注；
# > 以 **「深入解析」** 为小标题的专题段落则融合自 pi-tau《An Even More Annotated
# > Transformer》，专门拆解架构设计背后的数学动机与代码实现细节。

# %% [markdown] id="7phVeWghTsp_"
# # 背景

# %% [markdown] id="83ZDS91dTsqA"
#
# 减少序列顺序计算的目标，同样构成了 Extended Neural GPU、ByteNet 与 ConvS2S
# 的设计基础。这些模型均以卷积神经网络为基本构建模块，对所有输入与输出位置并行计算隐藏表示。
# 在这类模型中，关联任意两个输入或输出位置的信号所需的运算次数，会随位置间距的增大而增长——在
# ConvS2S 中呈线性增长，在 ByteNet 中呈对数增长。这使得学习远距离位置之间的依赖关系变得更加困难。
# 在 Transformer 中，这一运算次数被缩减为常数级；虽然对注意力加权后的位置求平均会折损一部分有效分辨率，
# 但我们通过多头注意力（Multi-Head Attention）抵消了这一影响。
#
# 自注意力（Self-Attention，有时也称内部注意力 Intra-Attention）是一种关联单个序列内部不同位置、
# 进而求出该序列表示的注意力机制。自注意力已在阅读理解、生成式摘要、文本蕴含以及学习任务无关的句子表示等诸多任务中取得成功。
# 端到端记忆网络（End-to-End Memory Networks）建立在循环注意力机制而非沿序列对齐的循环结构之上，
# 并在简单语言问答和语言建模任务中展现了良好表现。
#
# 但据我们所知，Transformer 是第一个完全依靠自注意力来计算输入与输出表示，
# 而不借助沿序列对齐的循环神经网络（RNN）或卷积操作的序列转换模型。

# %% [markdown]
# # 第一部分：模型架构

# %% [markdown] id="pFrPajezTsqB"
# # 模型架构

# %% [markdown] id="ReuU_h-fTsqB"
#
# 当前主流的神经序列转换模型大多采用编码器-解码器（Encoder-Decoder）结构
# [(文献)](https://arxiv.org/abs/1409.0473)。其中，编码器将符号表示的输入序列
# $(x_1, \dots, x_n)$ 映射为连续表示序列 $\mathbf{z} = (z_1, \dots, z_n)$。
# 给定 $\mathbf{z}$ 后，解码器再逐个元素地生成符号输出序列 $(y_1, \dots, y_m)$。
# 模型在每一步都是自回归（auto-regressive）的
# [(文献)](https://arxiv.org/abs/1308.0850)：生成下一个符号时，会把此前已生成的符号一并作为附加输入。


# %% id="k0XGXhzRTsqB"
class EncoderDecoder(nn.Module):
    """
    标准的编码器-解码器架构，是本模型及众多序列模型的基础骨架。
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        "接收并处理带掩码的源序列与目标序列。"
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


# %% id="NKGoH2RsTsqC"
class Generator(nn.Module):
    "定义标准的线性投影 + log_softmax 词元生成步骤。"

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return log_softmax(self.proj(x), dim=-1)


# %% [markdown] id="mOoEnF_jTsqC"
#
# Transformer 沿用了这一总体架构，在编码器和解码器中均采用堆叠的自注意力层与逐位置全连接层，
# 分别对应下图（原论文图 1）的左半部分与右半部分。

# %% [markdown] id="oredWloYTsqC"
# ![](images/ModalNet-21.png)


# %% [markdown] id="bh092NZBTsqD"
# ## 编码器与解码器堆叠
#
# ### 编码器
#
# 编码器由 $N=6$ 个结构完全相同的层堆叠而成。


# %% id="2gxTApUYTsqD"
def clones(module, N):
    "深拷贝生成 N 个结构相同但参数独立的层。"
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# %% id="xqVTz9MkTsqD"
class Encoder(nn.Module):
    "核心编码器是由 N 层堆叠而成的模块栈。"

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        "将输入序列（及掩码）依次传入每一层，最后做一次层归一化。"
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# %% [markdown] id="GjAKgjGwTsqD"
#
# 我们在每个层内部的两个子层外围分别添加残差连接（Residual Connection）
# [(文献)](https://arxiv.org/abs/1512.03385)，随后接上层归一化（LayerNorm）
# [(文献)](https://arxiv.org/abs/1607.06450)。


# %% id="3jKa_prZTsqE"
class LayerNorm(nn.Module):
    "构造层归一化（LayerNorm）模块（详见原文献）。"

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


# %% [markdown] id="nXSJ3QYmTsqE"
#
# 也就是说，每个子层的输出为 $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$，其中
# $\mathrm{Sublayer}(x)$ 是该子层自身实现的函数。我们将 Dropout
# [(文献)](http://jmlr.org/papers/v15/srivastava14a.html)
# 作用在每个子层的输出上，再将其与子层输入相加并做归一化。
#
# 为了便于建立残差连接，模型中的所有子层以及词嵌入层的输出维度均统一设为
# $d_{\text{model}}=512$。


# %% id="U1P7zI0eTsqE"
class SublayerConnection(nn.Module):
    """
    残差连接配合层归一化。
    注意：为了简化代码并提升训练稳定性，此处把层归一化放在子层之前（Pre-LN），而非最后。
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "对任意输入输出维度一致的子层施加 Pre-LN 与残差连接。"
        return x + self.dropout(sublayer(self.norm(x)))


# %% [markdown] id="ML6oDlEqTsqE"
#
# 编码器的每一层包含两个子层：第一个是多头自注意力机制，第二个是简单的逐位置全连接前馈网络。


# %% id="qYkUFr6GTsqE"
class EncoderLayer(nn.Module):
    "编码器层由自注意力子层与逐位置前馈网络子层组成（具体实现见下文）。"

    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        "按照原论文图 1（左侧）连接两个子层。"
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


# %% [markdown] id="pitau_encoder_deep_dive"
# #### 深入解析：残差连接的双重作用与前置层归一化（Pre-LN vs. Post-LN）
#
# 在 `EncoderLayer` 中，自注意力子层和前馈网络子层后面都挂接了残差连接，所有子层维度均保持为
# $d_{\text{model}}$。这一设计承担着**双重职责**：
#
# 1. **畅通深层梯度并防止退化**：与 ResNet 的原理相同，残差支路使网络可以通过不断堆叠更多编码器块来提升表达能力。
#    如果更深的模型只需复现浅层模型的效果，多出来的层只需学习令残差项 $f(x) = 0$ 即可，梯度也能沿恒等支路直接回传。
# 2. **跨层保留序列的位置信息（尤为关键）**：如果没有残差连接，底部注入的位置编码在经过第一层自注意力的加权平均后就会被大幅冲淡甚至抹平；
#    后续自注意力层将不得不纯粹依靠输入特征重新猜测词元顺序，而这几乎是不可能完成的任务。残差连接像一条主干道，把位置编码一路传递到顶层。
#
# 细心的读者还会发现代码与原论文公式的一处关键差异：原论文写的是**后置层归一化（Post-LN）**，即
# $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$；而上方
# `SublayerConnection.forward` 实际编写的却是
# `x + self.dropout(sublayer(self.norm(x)))`，即把 `LayerNorm` 移到了子层入口处，
# 称为**前置层归一化（Pre-LN）**。
#
# ![标准 Post-LN 编码器块（左）与前置层归一化 Pre-LN 编码器块（右）](images/pi-tau/encoder.png)
#
# 为什么现代实现普遍改用 Pre-LN？首先，`LayerNorm` 紧贴在自注意力层之前，能确保送入注意力层的输入始终具备零均值与单位方差，
# 这直接决定了注意力点积得分的方差尺度（下文推导缩放因子 $\sqrt{d_k}$ 时会再次用到这一性质）。其次，后续研究
# [(Xiong et al., 2020)](https://arxiv.org/abs/2002.04745) 证明，Pre-LN
# 在初始化阶段具有更平稳的梯度范数，甚至无需学习率预热（Warm-up）阶段也能稳定收敛。
#
# 不过，改用 Pre-LN 后，每个块只对**输入**做归一化，从最后一个编码器块流出的残差主干输出本身尚未归一化。
# 这正是上方 `Encoder`（以及下文 `Decoder`）在堆叠完 $N$ 层之后，必须在末尾额外补上一层
# `self.norm(x)` 的根本原因。


# %% [markdown] id="7ecOQIhkTsqF"
# ### 解码器
#
# 解码器同样由 $N=6$ 个结构完全相同的层堆叠而成。


# %%
class Decoder(nn.Module):
    "通用的 N 层带掩码解码器。"

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# %% [markdown] id="dXlCB12pTsqF"
#
# 除了编码器层原有的两个子层之外，解码器层还在二者之间插入了第三个子层，对编码器栈的输出执行多头注意力。
# 与编码器相同，我们在每个子层外围均使用残差连接，并配以层归一化。


# %% id="M2hA1xFQTsqF"
class DecoderLayer(nn.Module):
    "解码器层由掩码自注意力、交叉注意力（src_attn）与前馈网络三个子层组成。"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        "按照原论文图 1（右侧）依次连接三个子层。"
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


# %% [markdown] id="FZz5rLl4TsqF"
#
# 我们还改造了解码器栈中的自注意力子层，阻止当前位置关注后续位置。这种掩码机制，加上输出词嵌入整体右移一个位置的设计，
# 共同确保了对位置 $i$ 的预测只能依赖位置小于 $i$ 的已知输出。


# %% id="QN98O2l3TsqF"
def subsequent_mask(size):
    "遮蔽后续位置：生成下三角为 True 的后续位置掩码（Subsequent Mask，又称因果掩码）。"
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    return subsequent_mask == 0


# %% [markdown] id="Vg_f_w-PTsqG"
#
# > 下方的注意力掩码热力图展示了每个目标词位置（纵轴/行）被允许查看的历史位置（横轴/列）。
# > 训练期间，当前词元无法偷看未来的后续词元。


# %% id="ht_FtgYAokC4"
def example_mask():
    LS_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "Subsequent Mask": subsequent_mask(20)[0][x, y].flatten(),
                    "Window": y,
                    "Masking": x,
                }
            )
            for y in range(20)
            for x in range(20)
        ]
    )

    return (
        alt.Chart(LS_data)
        .mark_rect()
        .properties(height=250, width=250)
        .encode(
            alt.X("Window:O", title="允许关注的位置（列）"),
            alt.Y("Masking:O", title="当前目标词位置（行）"),
            alt.Color(
                "Subsequent Mask:Q",
                title="是否可见",
                scale=alt.Scale(scheme="viridis"),
            ),
        )
        .interactive()
    )


show_example(example_mask)


# %% [markdown] id="pitau_decoder_mask_deep_dive"
# #### 深入解析：解码器信息流、因果掩码与批次填充掩码
#
# 对比 `EncoderLayer` 与 `DecoderLayer`，解码器块接收形状为
# $B \times T_{\text{tgt}} \times d_{\text{model}}$ 的目标序列以及形状为
# $B \times T_{\text{src}} \times d_{\text{model}}$ 的编码器记忆 `memory`，核心差别体现在两处：
#
# 1. **因果掩码自注意力（Causal Self-Attention）**：第一个子层在目标序列内部做自注意力，
#    借助 `subsequent_mask` 生成的**后续位置掩码（Subsequent Mask，又称因果掩码 Causal Mask）**
#    遮蔽掉主对角线上方的未来位置，强制保持下三角自回归特性。
# 2. **交叉注意力（Cross-Attention）**：第二个子层 `src_attn(x, m, m, src_mask)`
#    仅用目标序列 `x` 生成**查询（Query）**，而用编码器输出的源序列表示 `m` 生成**键（Key）**与**值（Value）**。
#    此时编码器输出相当于一座只读的“键值记忆库”，解码器在生成每个目标词时都会向它发起检索，
#    因此单个注意力头在每条样本上产生的交叉注意力得分矩阵形状为 $T_{\text{tgt}} \times T_{\text{src}}$。
#
# ![前置层归一化（Pre-LN）Transformer 解码器块结构](images/pi-tau/decoder.png)
#
# 除了防止信息向左/未来泄漏的**因果掩码**，批处理训练中还离不开另一类掩码——**填充掩码（Padding Mask）**。
# 同一批次（Batch）内的句子长短不一，较短的句子会在末尾补齐填充词元（`<blank>` 或 `<pad>`）。
# 我们必须把这些填充位置遮蔽掉，防止真实词元把注意力分配给无意义的占位符。
#
# ![批次填充序列的掩码示意（True 表示该位置参与注意力运算）](images/pi-tau/mask.png)
#
# 如上图所示，严格意义上的序列内有效交互掩码对每条样本各不相同，完整形状为 $B \times T \times T$。
# 但在实际代码中（参见第二部分的 `Batch` 类），源序列填充掩码只需构造为
# $B \times 1 \times T_{\text{src}}$（在倒数第二维即查询轴上留出广播维度
# `unsqueeze(-2)`）。尽管直接广播与上图的对称方阵在填充行上略有差异，但在数学上效果完全等价：
# 只要没有任何位置去关注**作为键（列）的填充位置**即可，至于填充位置自己作为查询去关注谁根本无关紧要，
# 因为后续损失函数与有效输出都会直接忽略填充位置。而在解码器自注意力中，`tgt_mask`
# 会将填充掩码与下三角因果掩码取逻辑与（`&`），同时满足两项约束。


# %% [markdown] id="Qto_yg7BTsqG"
# ### 注意力机制
#
# 注意力函数可以描述为将一组查询（Query）和一系列键值对（Key-Value Pairs）映射为输出的过程，
# 其中查询、键、值和输出均为向量。输出由值的加权求和给出，而分配给每个值的权重则由查询与对应键之间的相容性函数
# （Compatibility Function）算出。
#
# 我们将本文采用的注意力机制称为“缩放点积注意力”（Scaled Dot-Product Attention）。
# 其输入由维度为 $d_k$ 的查询与键、以及维度为 $d_v$ 的值组成。我们算出查询与所有键的点积，
# 将每个结果除以 $\sqrt{d_k}$，再施加 Softmax 函数，即可获得作用在各个值上的权重。
#
# ![](images/ModalNet-19.png)


# %% [markdown] id="EYJLWk6cTsqG"
#
# 在实际实现中，我们会把一批查询打包成矩阵 $Q$ 同时计算注意力函数；键和值也同样打包成矩阵 $K$ 和 $V$。
# 输出矩阵的计算公式如下：
#
# $$
#    \mathrm{Attention}(Q, K, V) =
#    \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
# $$


# %% id="qsoVxS5yTsqG"
def attention(query, key, value, mask=None, dropout=None):
    "计算缩放点积注意力（Scaled Dot-Product Attention）。"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


# %% [markdown] id="jUkpwu8kTsqG"
#
# 最常用的两种注意力函数是加性注意力（Additive Attention）[(文献)](https://arxiv.org/abs/1409.0473)
# 与点积（乘性）注意力（Dot-Product Attention）。点积注意力除了缺少缩放因子
# $\frac{1}{\sqrt{d_k}}$ 外，与我们的算法完全一致。加性注意力则使用包含单个隐藏层的前馈网络来计算相容性函数。
# 虽然两者的理论计算复杂度相近，但在实践中点积注意力要快得多，空间开销也更省，因为它可以底层直接调用高度优化的矩阵乘法算子。
#
# 当 $d_k$ 较小时，两种机制的表现不相上下；但当 $d_k$ 较大时，不带缩放的点积注意力表现不如加性注意力
# [(文献)](https://arxiv.org/abs/1703.03906)。我们推测，对于较大的 $d_k$，点积结果的绝对值会变得很大，
# 从而把 Softmax 函数推入梯度极小的饱和区（为了说明点积为何会变大，不妨假设向量 $q$ 和 $k$
# 的各个分量是均值为 $0$、方差为 $1$ 的相互独立随机变量，那么它们的点积
# $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的均值为 $0$，方差则为 $d_k$）。
# 为了抵消这一影响，我们用 $\frac{1}{\sqrt{d_k}}$ 对点积结果做缩放。


# %% [markdown] id="pitau_attention_deep_dive"
# #### 深入解析：从独立线性编码到 QKV 低秩分解与软键值检索
#
# 为什么要把注意力设计成 $Q$、$K$、$V$ 三个矩阵的形式？不妨顺着序列建模的演进脉络一步步推导：
#
# 假设输入序列为 $x_1, x_2, \dots, x_T$，我们希望为每个位置 $x_i$ 生成一个融合了全句背景信息的编码向量 $z_i$。
# RNN 通过按时间步顺序展开来实现这一点，但顺序依赖导致无法并行。如果我们改用逐位置独立的线性映射
# $z_i = x_i W$，虽然所有位置都能并行计算，但每个 $z_i$ 与序列中其余位置完全无关，丢失了上下文交互。
#
# 自注意力层的核心思路是：**先并行算出每个位置的独立特征，再按相关性加权组合**。具体而言，先为每个 $x_j$
# 算出一个**值编码（Value）** $v_j = x_j V$，再令最终输出 $z_i$ 为所有位置值编码的加权平均：
#
# $$ z_i = \sum_j \alpha_{ij} v_j $$
#
# 权重 $\alpha_{ij}$ 应当衡量位置 $i$ 与位置 $j$ 的关联紧密程度：越相关，$x_i$ 就越应该“关注” $x_j$。
# 衡量两个向量接近程度最直接的工具是内积 $\text{score}(i, j) = x_i x_j^T$。但直接做内积是对称的——这意味着
# “$x_i$ 对 $x_j$ 的关注度”永远等于“$x_j$ 对 $x_i$ 的关注度”，而在自然语言中（例如代词指代先行词），关联往往是不对称的。
#
# 为了打破对称性，我们在中间引入一个可学习的交互矩阵 $W$，令得分为 $x_i W x_j^T$。更进一步，我们将 $W$
# 分解为两个矩阵的乘积 $W = Q K^T$，于是未归一化的注意力得分变为：
#
# $$ \text{score}(i, j) = x_i Q K^T x_j^T = q_i k_j^T $$
#
# 其中 $q_i = x_i Q$ 称为**查询向量（Query）**，$k_j = x_j K$ 称为**键向量（Key）**。对得分施加 Softmax
# 归一化后与值向量相乘，便得到整句的向量化表达 $z_i = \mathrm{softmax}(x_i Q K^T X^T) X V$。
# 训练的目标，本质上就是让模型学会把相互匹配的查询与键映射到嵌入空间中彼此靠近的位置。
#
# ![缩放点积注意力的矩阵运算过程](images/pi-tau/attention.png)
#
# 这里自然会引出四个常被忽略的关键问题：
#
# 1. **既然 $Q$ 和 $K$ 永远以乘积 $Q K^T$ 的形式出现，为什么不直接学习一个矩阵 $W$，非要拆成两个矩阵？**
#    除了让“查询-键-值”的物理意义更清晰外，真正的决定性原因在于**低秩正则化与参数效率**。
#    如果直接学习 $W$，它的尺寸必须是 $d_{\text{model}} \times d_{\text{model}}$；
#    而拆成两个矩阵后，可以把查询和键投影到维度小得多的子空间 $d_k \ll d_{\text{model}}$
#    （每个矩阵仅需 $d_{\text{model}} \times d_k$ 个参数），从而强制约束乘积矩阵 $W = Q K^T$
#    的秩不超过 $d_k$。判定词元之间是否匹配根本不需要动用完整的 $d_{\text{model}}$
#    维高维空间，低维子空间足以胜任，还能有效抑制过拟合。
# 2. **如何直观理解“查询-键-值”？——键值数据库的软检索（Soft Lookup）**
#    我们可以把注意力层看作一次针对键值存储（Key-Value Store）的**软检索**。在普通字典或数据库的硬检索（下图左）中，
#    查询只会精确命中某一个键，并原样返回其对应的值；而在注意力的软检索（下图右）中，查询会与**所有**键计算匹配度，获得介于
#    $0$ 到 $1$ 之间的连续权重，再将所有值按权重加权求和后返回。
#    在**自注意力**中，这座键值库由当前序列自身构建；而在解码器的**交叉注意力**中，
#    键值库由编码器处理后的源语言序列构建，目标序列的每个位置像查询外部记忆库一样检索源序列信息。
#
# ![标准键值表硬检索（左）与注意力机制软检索（右）](images/pi-tau/key-value-store.png)
#
# 3. **推导 $\mathrm{Var}(q_i k_j^T) = d_k$ 时，假设 $q$ 与 $k$ 零均值、单位方差凭什么成立？**
#    这并非凭空假设，而是由前文的 **LayerNorm** 与后文的 **Xavier 参数初始化**
#    共同保障的数学性质：进入线性层前，`LayerNorm` 已将输入 $x$ 标准化为零均值、单位方差；
#    而 $Q$、$K$ 线性层采用保方差的 Xavier 初始化（标准差正比于
#    $\sqrt{2 / (\text{fan\_in} + \text{fan\_out})}$），因此投影后的 $q_i$ 和 $k_j$
#    确实近似保持单位方差，其点积标准差恰为 $\sqrt{d_k}$。若不除以 $\sqrt{d_k}$，
#    过大的方差会让 Softmax 把几乎全部权重押在某一个随机元素上，其余位置权重归零、梯度消失。
# 4. **隐藏的实现细节：为什么把 Dropout 直接作用在注意力概率矩阵 `p_attn` 上？**
#    观察上方 `attention()` 函数的 `p_attn = dropout(p_attn)`：在将注意力权重与
#    `value` 相乘之前直接随机丢弃一部分注意力权重（并对保留项做 $1/(1-p)$ 放大），
#    会导致每一行的注意力权重之和不再等于 $1$！原论文正文对此只字未提，但官方实现以及后来的 BERT、GPT
#    全都沿用了这一技巧——它能迫使模型不要把预测完全寄托在单一上下文词元上；而在评估与推理阶段 Dropout 关闭，权重之和依然严格为 $1$。


# %% [markdown] id="bS1FszhVTsqG"
# ![](images/ModalNet-20.png)


# %% [markdown] id="TNtVyZ-pTsqH"
#
# 多头注意力允许模型在不同位置联合关注来自不同表示子空间的信息。如果只使用单个注意力头，加权平均操作会妨碍这种能力。
#
# $$
# \mathrm{MultiHead}(Q, K, V) =
#     \mathrm{Concat}(\mathrm{head_1}, \dots, \mathrm{head_h})W^O \\
#     \text{其中}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
# $$
#
# 其中各投影矩阵均为可学习参数：$W^Q_i \in \mathbb{R}^{d_{\text{model}} \times d_k}$、
# $W^K_i \in \mathbb{R}^{d_{\text{model}} \times d_k}$、
# $W^V_i \in \mathbb{R}^{d_{\text{model}} \times d_v}$ 以及
# $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$。
#
# 本文采用 $h=8$ 个并行的注意力层（即注意力头）。对每个头，我们令
# $d_k = d_v = d_{\text{model}}/h = 64$。由于每个头的维度按比例缩减，总计算开销与全维度的单头注意力大体相当。


# %% id="D2LBMKCQTsqH"
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        "接收模型总维度与注意力头数。"
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # 默认假定 d_v 始终等于 d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        "实现原论文图 2 的多头注意力计算流程。"
        if mask is not None:
            # 在头维度（dim=1）扩展，使同一掩码广播至所有 h 个注意力头
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) 在整个批次上一次性完成线性投影，并将 d_model 拆分为 h x d_k
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) 对所有头投影后的张量批量执行缩放点积注意力
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) 通过 transpose 与 view 完成多头拼接（Concat），再经输出线性层投影
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)


# %% [markdown] id="pitau_mha_deep_dive"
# #### 深入解析：突破单头焦点的多头拆分与单矩阵打包技巧
#
# 即便引入了 $\sqrt{d_k}$ 缩放，单个 Softmax 分布仍很容易被某一个得分突出的值向量 $v_j$ 主导。
# 为了让输出 $z_i$ 能够同时聚焦于多个不同位置的词元（例如一个头关注句法主语，另一个头关注修饰形容词），多头注意力并行准备了
# $h$ 组独立的 $(Q, K, V)$ 投影，最后把各头输出拼接起来再经输出矩阵 $W^O$ 融合回 $d_{\text{model}}$ 维空间。
# 注意查询与键必须处于同一维度空间才能做点积，而值维度理论上可以不同，但工程上通常统一取
# $d_k = d_v = d_{\text{model}} / h$，这样增加头数并不会增加总参数量。
#
# 在 `MultiHeadedAttention` 的代码实现中，有一个非常经典的工程优化：我们并没有真的实例化 $3h$ 个尺寸为
# $d_{\text{model}} \times d_k$ 的小线性层并用循环逐头调用，而是只定义了三个
# $d_{\text{model}} \times d_{\text{model}}$ 的大线性层（`self.linears` 的前三个元素），
# 通过一次大矩阵乘法算出所有头的投影，再用
# `.view(nbatches, -1, self.h, self.d_k).transpose(1, 2)`
# 把张量重排为 `(B, h, T, d_k)`，让 GPU 在单次批量矩阵乘法中并行算完所有 $h$ 个头的注意力。
# 拼接各头时则是上述重排的逆操作：先 `transpose(1, 2)` 把头维度换回后面，调用 `.contiguous()`
# 确保底层内存连续，最后 `.view(nbatches, -1, self.h * self.d_k)` 拍平并送入第四个线性层 $W^O$。


# %% [markdown] id="EDRba3J3TsqH"
# ### 注意力机制在模型中的应用
#
# Transformer 以三种不同方式使用多头注意力：
#
# 1) 在“编码器-解码器注意力”（即交叉注意力）层中，查询来自前一个解码器层，而作为记忆的键和值则来自编码器的最终输出。
# 这使得解码器中的每个位置都能关注输入序列的所有位置，模拟了序列到序列模型中经典的编码器-解码器注意力机制，例如
# [(文献)](https://arxiv.org/abs/1609.08144)。
#
# 2) 编码器包含自注意力层。在自注意力层中，所有的键、值和查询都来自同一处——在这里即编码器前一层的输出。
# 编码器中的每个位置都可以关注编码器前一层的所有位置。
#
# 3) 类似地，解码器中的自注意力层允许解码器中的每个位置关注解码器中截至该位置（含该位置本身）的所有位置。
# 为了保持自回归性质，我们必须阻止解码器中出现向左（即从未来流向当前）的信息流。我们在缩放点积注意力内部通过掩码实现这一点：
# 将 Softmax 输入中所有对应非法连接的位置全部置为 $-\infty$（代码中设为 `-1e9`）。

# %% [markdown] id="M-en97_GTsqH"
# ## 逐位置前馈网络
#
# 除注意力子层外，编码器和解码器中的每一层还包含一个全连接前馈网络（FFN），该网络以相同但彼此独立的方式作用在序列的每一个位置上。
# 它由两个线性变换以及夹在中间的一个 ReLU 激活函数组成：
#
# $$\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2$$
#
# 虽然同一层内不同位置共享相同的线性变换参数，但层与层之间的参数各自独立。另一种等价的描述方式是：两个卷积核大小为 1 的一维卷积。
# 输入与输出的维度均为 $d_{\text{model}}=512$，中间隐藏层的维度则为 $d_{ff}=2048$。


# %% id="6HHCemCxTsqH"
class PositionwiseFeedForward(nn.Module):
    "实现逐位置前馈网络（FFN）方程。"

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


# %% [markdown] id="pitau_ffn_deep_dive"
# #### 深入解析：为什么注意力层之后必须紧跟逐位置非线性网络？
#
# 初看之下，自注意力层已经包含了 Softmax 非线性变换，为什么每个块里还要再加一个两层 MLP？关键在于：
# **对于值向量（Value）而言，自注意力层内部没有任何逐元素非线性激活**。一旦注意力权重 $\alpha_{ij}$ 确定，该层的输出
# $z_i = \sum_j \alpha_{ij} (x_j W^V) W^O$
# 就只是输入向量的纯线性组合。如果直接把多个自注意力层叠在一起而不插入逐元素非线性层，
# 深层堆叠很大程度上只会退化为对值向量的反复重平均，难以提炼出高阶非线性特征。
#
# 因此，Transformer 在每个自注意力层后都安排了一个小型双层感知机，对每个位置的输出向量单独做非线性后处理。中间层维度通常设为
# $2\sim 8 \times d_{\text{model}}$（此处为 $4 \times 512 = 2048$）：
# 相比窄而深的网络，这种**宽而浅**的结构在 GPU 上更容易高度并行化。
#
# 那么，能否把这里的逐位置 MLP（等价于核大小为 1 的卷积）换成真正的局部卷积？在语音合成模型
# [FastSpeech (Ren et al., 2019)](https://arxiv.org/abs/1905.09263) 的 FFT 块中，
# 作者确实把这两个线性层替换成了两个核大小大于 1 的一维卷积层——因为在语音任务的字符或音素序列中，
# 相邻帧之间的局部连续性远比自然语言词序列紧密得多。

# %% [markdown] id="dR1YM520TsqH"
# ## 词嵌入与 Softmax
#
# 与其他序列转换模型类似，我们使用可学习的词嵌入（Embeddings）将输入词元和输出词元转换为维度为
# $d_{\text{model}}$ 的向量。我们同样使用常规的可学习线性变换与 Softmax 函数，将解码器输出转换为预测下一个词元的概率分布。
# 在本模型中，我们在两个词嵌入层以及 Softmax 之前的线性变换层之间共享同一个权重矩阵，做法类似于
# [(文献)](https://arxiv.org/abs/1608.05859)。在词嵌入层中，我们会将这些权重乘以
# $\sqrt{d_{\text{model}}}$。


# %% id="pyrChq9qTsqH"
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


# %% [markdown] id="pitau_embeddings_deep_dive"
# #### 深入解析：三处权重共享的适用边界与初始化方差冲突
#
# 注意到编码器与解码器主干接收的都是连续向量序列——只要数据本身已经向量化（例如音频帧或图像块），就可以直接送入 Transformer 块。
# 而处理自然语言时，我们需要先用嵌入层把离散词元索引映射为稠密向量。原论文第 3.4 节提到了两重权重共享机制，背后藏着耐人寻味的工程权衡：
#
# 1. **源语言与目标语言共享词嵌入矩阵，在机器翻译里真的合理吗？**
#    在文本摘要或问答等单语任务中，输入与输出共用同一套词表，共享词嵌入顺理成章。但在跨语言机器翻译中，两种语言的词表似乎截然不同，为什么要共享？
#    奥秘在于**字节对编码（BPE）子词词表**：研究表明
#    [(Press & Wolf, 2016)](https://arxiv.org/abs/1608.05859)，
#    在英语-德语或英语-法语翻译中，采用子词切分后竟有约 **85%～90%** 的子词在双语间是共用的！
#    因此在印欧语系相近语种间共享词表与嵌入矩阵确实行之有效；但若面对书写系统迥异的语种（如中英翻译）
#    或采用独立分词词表（如本文第三部分的德英词级词表），为源端和目标端分别维护独立的嵌入矩阵则更为稳妥。
# 2. **目标词嵌入与输出投影层共享权重，以及 $\sqrt{d_{\text{model}}}$ 缩放因子的由来**
#    将目标词嵌入矩阵复用于解码器末尾的线性输出层（PyTorch 中 `nn.Linear(d_model, vocab)`
#    的权重形状恰好也是 `(vocab, d_model)`，连转置都省了），既能显著削减词表参数量，也能改善训练表现。
#    但这会引发一场尖锐的**初始化方差冲突**：
#    - **作为末尾线性投影层**：其输出直接送入 Softmax，为避免初始对数几率（Logits）方差过大导致
#      Softmax 饱和，权重必须采用类似 Xavier 的缩方差初始化，标准差约为
#      $1 / \sqrt{d_{\text{model}}}$。
#    - **作为词嵌入查表层**：查表只是按索引取出一行向量，不做矩阵求和；若权重标准差为
#      $1 / \sqrt{d_{\text{model}}}$（下文 `make_model` 对所有二维以上参数统一调用
#      `xavier_uniform_` 时同样如此），查出的词向量元素方差就只有 $1 / d_{\text{model}}$，
#      与后续幅值为 $\mathcal{O}(1)$ 的位置编码直接相加时，词义信号几乎会被位置信号淹没！
#
#    正因如此，在 `Embeddings.forward` 中将查表结果乘上 $\sqrt{d_{\text{model}}}$，
#    就能把词嵌入的尺度重新拉回 $\mathcal{O}(1)$，使其与位置编码处于同一量级，同时兼顾末尾投影层的方差要求。

# %% [markdown] id="vOkdui-cTsqH"
# ## 位置编码
#
# 由于我们的模型既不包含循环结构，也不包含卷积操作，为了让模型能够利用序列的先后顺序，
# 我们必须注入关于词元在序列中相对或绝对位置的信息。为此，我们在编码器栈和解码器栈底部的输入词嵌入上叠加了
# “位置编码”（Positional Encodings）。
# 位置编码与词嵌入具有相同的维度 $d_{\text{model}}$，因此二者可以直接按元素相加。位置编码有多种选择，既可以是学习出来的，也可以是固定的
# [(文献)](https://arxiv.org/pdf/1705.03122.pdf)。
#
# 本文使用不同频率的正弦和余弦函数构造位置编码：
#
# $$PE_{(pos,2i)} = \sin\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
#
# $$PE_{(pos,2i+1)} = \cos\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
#
# 其中 $pos$ 表示序列位置，$i$ 表示维度下标。也就是说，位置编码的每一个维度都对应一条正弦曲线，
# 其波长从 $2\pi$ 到 $10000 \cdot 2\pi$ 呈等比数列递增。
# 我们之所以选择这一函数，是因为我们假设它能让模型轻松学会按相对位置分配注意力：
# 对于任意固定的位置偏移量 $k$，$PE_{pos+k}$ 都可以表示为 $PE_{pos}$ 的线性函数。
#
# 此外，我们还会对编码器栈和解码器栈中“词嵌入与位置编码之和”施加 Dropout。
# 在基础模型（Base Model）中，我们取丢弃率 $P_{\text{drop}}=0.1$。


# %% id="zaHGD4yJTsqH"
class PositionalEncoding(nn.Module):
    "实现正余弦位置编码函数。"

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 在对数空间一次性预计算好位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


# %% [markdown] id="EfHacTJLTsqH"
#
# > 下方图表展示了位置编码如何随序列位置变化叠加正余弦波：每一个维度都对应着不同的频率与相位偏移。


# %% id="rnvHk_1QokC6" type="example"
def example_positional():
    pe = PositionalEncoding(20, 0)
    y = pe.forward(torch.zeros(1, 100, 20))

    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "embedding": y[0, :, dim],
                    "dimension": dim,
                    "position": list(range(100)),
                }
            )
            for dim in [4, 5, 6, 7]
        ]
    )

    return (
        alt.Chart(data)
        .mark_line()
        .properties(width=800)
        .encode(
            x=alt.X("position", title="序列位置（pos）"),
            y=alt.Y("embedding", title="位置编码值"),
            color=alt.Color("dimension:N", title="特征维度"),
        )
        .interactive()
    )


show_example(example_positional)


# %% [markdown] id="g8rZNCrzTsqI"
#
# 我们也尝试过改用可学习的位置嵌入 [(文献)](https://arxiv.org/pdf/1705.03122.pdf)，
# 发现两种方案产生的实验结果几乎一致。我们最终选择了正余弦版本，因为它有望让模型外推到比训练期间所见序列更长的序列长度。


# %% [markdown] id="pitau_pos_embed_deep_dive"
# #### 深入解析：注意力的置换等变性、`register_buffer` 设备同步与可学习位置编码
#
# 从数学性质上看，纯粹的自注意力层与逐位置前馈网络都具有**置换等变性（Permutation Equivariance）**：
# 如果不加位置编码，把输入句子里的词顺序随机打乱，编码器输出的向量序列也只是按完全相同的方式交换顺序，
# 每个词向量本身的数值丝毫不变。换言之，不带位置编码的注意力网络天生是“词袋”视角，毫无先后顺序概念。
#
# ![由缩放后的词嵌入与位置编码相加并经 Dropout 输出的完整嵌入模块](images/pi-tau/embedding.png)
#
# 围绕上图所示的完整嵌入模块，工程实现中有三处细节颇为关键：
#
# 1. **相加还是拼接？正余弦还是可学习参数？**
#    把词嵌入与位置编码按元素相加（而非在特征维拼接）能避免把后续所有线性层的输入维度翻倍。
#    至于固定正余弦与从头随机初始化的可学习位置嵌入（`nn.Parameter(torch.randn(max_len, d_model))`），
#    虽然原论文寄望于正余弦函数的长度外推性，但后来的 BERT、GPT 等主流模型多直接采用更简洁的可学习位置嵌入
#    （源端与目标端同样可共享同一位置嵌入矩阵）。
# 2. **为什么要用 `self.register_buffer("pe", pe)` 注册缓冲区？**
#    如果把 `pe` 存成普通 Python 属性（`self.pe = pe`），调用 `model.to("cuda")` 时它仍会留在
#    CPU 上，前向传播相加时就会报跨设备错误，除非每次 `forward` 都临时新建或拷贝张量到 GPU；
#    而如果存成 `nn.Parameter`，优化器又会错误地更新它。注册为模块 `buffer` 后，它既不会参与梯度更新，
#    又能随模型自动迁移到同一计算设备（GPU/CPU），并在保存权重 `state_dict` 时一并持久化，
#    前向传播时直接按当前序列长度切片 `self.pe[:, :x.size(1)]` 即可。
# 3. **最大序列长度边界检查**：无论是预计算缓冲区还是可学习位置嵌入表，都受限于初始化时设定的
#    `max_len`（上方默认 `5000`）。在自定义位置嵌入查表实现中，一旦输入序列长度超过 `max_len`，
#    在 CUDA 设备上越界切片往往会抛出晦涩难懂的底层报错，因此在生产代码中显式校验 `T <= max_len` 是良好的防御习惯。

# %% [markdown] id="iwNKCzlyTsqI"
# ## 完整模型
#
# > 下面我们定义一个构造函数，把全部超参数与子模块组装成完整的 Transformer 模型。


# %% id="mPe1ES0UTsqI"
def make_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    "辅助函数：根据超参数构建完整的编码器-解码器 Transformer 模型。"
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )

    # 原论文官方代码中的关键细节：
    # 使用 Glorot / fan_avg（即 Xavier 均匀分布）初始化所有二维及以上的参数矩阵。
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# %% [markdown] id="pitau_full_model_deep_dive"
# #### 深入解析：全局数据流、跨层连接思考与训练时的教师强制（Teacher Forcing）
#
# 下图完整串联了 Pre-LN Transformer 从输入词元到输出词表得分的全链路数据流：
#
# ![Pre-LN Transformer 完整模型架构与数据流图](images/pi-tau/transformer.png)
#
# 审视整体架构的拼装方式，有两处核心机制值得深入体会：
#
# 1. **训练前向传播中的教师强制（Teacher Forcing）**：在训练阶段调用
#    `model.forward(src, tgt, src_mask, tgt_mask)` 时，输入源序列形状为
#    $B \times T_{\text{src}}$，目标序列形状为 $B \times T_{\text{tgt}}$，经 `Generator`
#    输出形状为 $B \times T_{\text{tgt}} \times V_{\text{tgt}}$ 的目标词表对数概率。
#    此时解码器采用**教师强制**策略——无论模型上一步预测了什么词，下一步送入解码器的始终是
#    **真实目标序列（Ground-Truth）**的前缀词元。
#    配合下三角因果掩码，整条目标序列的所有时间步得以在一次前向传播中全部并行算出！
# 2. **为什么所有解码器层都只查询编码器的“最后一层”输出？**
#    观察上图中间的横向连接线：编码器栈走完所有 $N$ 层（并通过顶层 `LayerNorm`）后，
#    将同一份最终编码表示作为键值记忆同时喂给解码器的**每一层**。这意味着哪怕是处于最底层的解码器块，
#    也只能查询源序列最高度抽象的最终语义表示。我们其实完全可以设想另一种类似 **U-Net**
#    的对称跳连方式——让第 $l$ 层解码器去查询第 $l$ 层编码器的输出，使浅层解码器能够利用更偏词法与句法的早期特征
#    （甚至把所有编码器层的输出拼接降维后一并提供给每层解码器）。
#    尽管这类变体偶有探讨，标准编码器-解码器 Transformer 依然凭借“仅共享顶层编码记忆”的简洁设计取得了极佳的通用效果。

# %% [markdown]
# ## 推理测试
#
# > 下面我们试着执行一次自回归推理步骤，生成模型的预测序列。我们尝试让模型直接记忆并复述输入序列；
# > 如你所见，由于模型尚未经过训练，此时的输出完全是随机生成的。在下一部分教程中，我们将构建完整的训练循环，
# > 真正教会模型背出 `1` 到 `10` 这串数字。


# %%
def inference_test():
    test_model = make_model(11, 11, 2)
    test_model.eval()
    src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    src_mask = torch.ones(1, 1, 10)

    memory = test_model.encode(src, src_mask)
    ys = torch.zeros(1, 1).type_as(src)

    for i in range(9):
        out = test_model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        prob = test_model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        ys = torch.cat(
            [ys, torch.empty(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )

    print("未训练模型的预测输出示例:", ys)


def run_tests():
    for _ in range(10):
        inference_test()


show_example(run_tests)


# %% [markdown] id="pitau_inference_deep_dive"
# #### 深入解析：自回归贪心解码与批量推理中的终止追踪
#
# 将上方的 `inference_test()` 与训练时的 `forward()` 对比，能清楚看到**训练并行、推理串行**的鲜明反差。
# 推理时手里没有真实的目标序列可供“教师强制”，模型只能采用**贪心解码（Greedy Decoding）**
# （或后文介绍的束搜索），一个词元接一个词元地自回归生成：
#
# 1. **源序列只需编码一次**：循环开始前先执行一次
#    `memory = test_model.encode(src, src_mask)`。由于源序列在生成过程中固定不变，
#    这份编码记忆 `memory` 可以在整个解码循环的每一步中反复复用，无需重复运行编码器。
# 2. **起始提示与逐步取尾**：用起始标记（`<bos>` / `<s>`，上方示例中用索引 `0` 表示）初始化已生成序列
#    `ys`。每轮循环将截至目前已生成的完整前缀 `ys` 送入解码器；虽然解码器会算出前缀每个位置的词表得分，
#    但我们**只取最后一个位置** `out[:, -1]` 通过 `torch.max` 选出概率最高的下一个词元，
#    拼接到 `ys` 末尾后进入下一轮。顺便一提，提示解码器开头的未必非得是专用 `<bos>` 标记，
#    你也可以传入词表中的任意前缀词元引导模型续写。
# 3. **真实场景下的批量 `<eos>` 终止追踪**：上方的玩具测试已知目标固定为 10 个数字，因此直接固定循环了 9 步。
#    而在机器翻译等真实变长生成任务中，模型会持续生成直至输出句末结束标记（`<eos>` / `</s>`）或达到最大长度上限 `max_len`。
#    当同时对一个批次（$B$ 条句子）做批量贪心解码时，不同句子吐出 `<eos>` 的步数往往先后不一：工程实现上通常会维护一个完成状态表
#    `done = {i: False for i in range(B)}`，每当第 $i$ 条样本生成 `<eos>` 时将其标记为
#    `True`，一旦所有样本均变为 `True` 便立即跳出循环（截断每条样本首个 `<eos>` 之后多余的词元），
#    并记得在推理前后妥善切换 `model.eval()` 与 `torch.no_grad()`。


# %% [markdown]
# # 第二部分：模型训练

# %% [markdown] id="05s6oT9fTsqI"
# # 训练
#
# 本节介绍模型的训练方案。

# %% [markdown] id="fTxlofs4TsqI"
#
# > 在进入论文的训练细节之前，我们先补充一些训练标准编码器-解码器模型所需的工具代码。
# > 首先定义一个 `Batch` 对象，用来存放训练用的源序列与目标序列，并统一构造注意力掩码。

# %% [markdown] id="G7SkCenXTsqI"
# ## 批处理与掩码


# %%
class Batch:
    """训练期间存放一批数据及其掩码的对象。"""

    def __init__(self, src, tgt=None, pad=2):  # 2 = <blank>
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        "创建同时屏蔽填充位置与未来词元的掩码。"
        tgt_mask = (tgt != pad).unsqueeze(-2)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(
            tgt_mask.data
        )
        return tgt_mask


# %% [markdown]
# #### 深入解析：为什么解码器输入与训练标签要错开一位？
#
# 在**教师强制（Teacher Forcing）**训练模式下，一条完整的目标序列首尾都带有特殊标记，例如
# `[<s>, y_1, y_2, ..., y_m, </s>]`。仔细观察 `Batch.__init__` 中的两行切片：
#
# - 送入解码器的输入是 `self.tgt = tgt[:, :-1]`（去掉最后一个元素）；
# - 计算损失所用的金标准标签是 `self.tgt_y = tgt[:, 1:]`（去掉第一个元素）。
#
# 为什么要这样错位切分？因为在自回归生成中，解码器在第 $0$ 个位置接收起始符 `<s>`，任务是预测第一个真实词元
# $y_1$；而在最后一个有效位置接收 $y_m$ 时，任务是**预测句末结束符 `</s>`**。我们绝不希望把结束符
# `</s>` 作为输入喂给解码器——一旦生成 `</s>`，序列就已经结束，无需继续向后预测；模型只需要学会在恰当的位置**输出**
# `</s>` 即可。
#
# 同时，`Batch` 完成了三项掩码与统计准备工作：
#
# 1. **源序列填充掩码（`src_mask`）**：直接将每个源词元与填充符 ID（`pad`）比较，得到形状为
#    $(B, 1, T_{\text{src}})$ 的布尔张量，屏蔽编码器自注意力与解码器交叉注意力中的 `<blank>` 填充位。
# 2. **目标序列复合掩码（`tgt_mask`）**：`make_std_mask` 将填充掩码
#    `(tgt != pad).unsqueeze(-2)` 与下三角**后续位置掩码**（即因果掩码
#    `subsequent_mask`）按位取逻辑与（`&`），一次性挡住填充词元和当前时刻之后的未来词元。
# 3. **有效词元计数（`ntokens`）**：统计 `tgt_y` 中非填充词元的总数，用于对损失函数做精确归一化，
#    避免填充比例不同的批次拉偏梯度尺度。

# %% [markdown] id="cKkw5GjLTsqI"
#
# > 接下来定义通用的训练与评估循环函数来追踪损失值。我们传入一个通用的损失计算函数，配合优化器与学习率调度器完成参数更新。

# %% [markdown] id="Q8zzeUc0TsqJ"
# ## 训练循环


# %%
class TrainState:
    """记录当前训练步数、梯度累积步数、样本数与已处理词元总数。"""

    step: int = 0  # 当前轮次内的步数
    accum_step: int = 0  # 梯度累积更新步数
    samples: int = 0  # 已使用的样本总数
    tokens: int = 0  # 已处理的词元总数


# %% id="2HAZD3hiTsqJ"
def run_epoch(
    data_iter,
    model,
    loss_compute,
    optimizer,
    scheduler,
    mode="train",
    accum_iter=1,
    train_state=TrainState(),
):
    """运行单个训练或验证轮次。"""
    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    n_accum = 0
    for i, batch in enumerate(data_iter):
        out = model.forward(
            batch.src, batch.tgt, batch.src_mask, batch.tgt_mask
        )
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.ntokens)
        # loss_node = loss_node / accum_iter
        if mode == "train" or mode == "train+log":
            loss_node.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += batch.ntokens
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            scheduler.step()

        total_loss += loss
        total_tokens += batch.ntokens
        tokens += batch.ntokens
        if i % 40 == 1 and (mode == "train" or mode == "train+log"):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            print(
                (
                    "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f "
                    + "| Tokens / Sec: %7.1f | Learning Rate: %6.1e"
                )
                % (i, n_accum, loss / batch.ntokens, tokens / elapsed, lr)
            )
            start = time.time()
            tokens = 0
        del loss
        del loss_node
    return total_loss / total_tokens, train_state


# %% [markdown]
# #### 深入解析：梯度累积与梯度裁剪
#
# 在实际训练 Transformer 时，反向传播阶段有两个常用的工程技巧：
#
# 1. **梯度累积（`accum_iter`）**：原论文每个批次包含约 25,000 个源词元和 25,000
#    个目标词元，单张消费级显卡往往装不下如此大的批次。`run_epoch` 每隔 `accum_iter` 个小批次才调用一次
#    `optimizer.step()` 和 `optimizer.zero_grad(set_to_none=True)`，
#    从而在有限显存下模拟大批次训练的梯度统计特性（严谨实现中还可按
#    `loss_node = loss_node / accum_iter` 缩放反传损失，以保持有效步长与 `accum_iter` 无关）。
# 2. **梯度裁剪（Gradient Clipping）**：深层注意力网络在训练初期或遇到异常长句时，偶尔会出现陡峭的梯度尖峰。在工程实践中（如
#    pi-tau 的实现），通常会在 `loss.backward()` 之后、`optimizer.step()` 之前加入一行全局范数裁剪：
#    `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`，将参数梯度的总 $L_2$
#    范数限制在 `1.0` 以内，能够显著提升训练过程的稳健性。

# %% [markdown] id="aB1IF0foTsqJ"
# ## 训练数据与批处理
#
# 我们在标准的 WMT 2014 英语-德语数据集上训练模型，该数据集包含约 450 万对平行句。句子采用字节对编码（BPE）表示，源语言与目标语言共享约
# 37,000 个词元的词表。对于英语-法语任务，我们使用规模大得多的 WMT 2014 英语-法语数据集，共包含 3,600 万个句子，并将词元切分为包含
# 32,000 个词片（WordPiece）的词表。
#
# 长度相近的句对会被归入同一批次。每个训练批次所含的句对大约覆盖 25,000 个源语言词元和 25,000 个目标语言词元。

# %% [markdown] id="F1mTQatiTsqJ" jp-MarkdownHeadingCollapsed=true tags=[]
# ## 硬件与训练耗时
#
# 我们在单台配备 8 张 NVIDIA P100 GPU 的机器上训练模型。对于采用本文所述超参数的基础模型（Base），每个训练步耗时约 0.4
# 秒，共训练 100,000 步（约 12 小时）。对于大模型（Big），每步耗时 1.0 秒，共训练 300,000 步（约 3.5 天）。

# %% [markdown] id="-utZeuGcTsqJ"
# ## 优化器
#
# 我们使用 Adam 优化器 [(文献)](https://arxiv.org/abs/1412.6980)，其中
# $\beta_1=0.9$、$\beta_2=0.98$、$\epsilon=10^{-9}$。训练过程中，我们按照下式动态调整学习率：
#
# $$
# \text{lrate} = d_{\text{model}}^{-0.5} \cdot
#   \min(\text{step\_num}^{-0.5},
#     \text{step\_num} \cdot \text{warmup\_steps}^{-1.5})
# $$
#
# 也就是说，在前 $\text{warmup\_steps}$ 个训练步内线性增大预热学习率，随后按步数平方根的倒数成比例衰减。我们取
# $\text{warmup\_steps}=4000$。

# %% [markdown] id="39FbYnt-TsqJ"
#
# > 注：这一部分非常关键，必须严格按照这套学习率日程配置来训练该模型。

# %% [markdown] id="hlbojFkjTsqJ"
#
# > 下面展示不同模型维度与预热步数超参数下的学习率变化曲线示例。


# %% id="zUz3PdAnVg4o"
def rate(step, model_size, factor, warmup):
    """
    为 LambdaLR 将第 0 步默认设为 1，避免对 0 求负指数幂。
    """
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))
    )


# %% id="l1bnrlnSV8J5" tags=[]
def example_learning_schedule():
    opts = [
        [512, 1, 4000],  # 示例 1
        [512, 1, 8000],  # 示例 2
        [256, 1, 4000],  # 示例 3
    ]

    dummy_model = torch.nn.Linear(1, 1)
    learning_rates = []

    # 遍历 opts 中的 3 组超参数配置
    for idx, example in enumerate(opts):
        # 每组配置模拟运行 20000 步
        optimizer = torch.optim.Adam(
            dummy_model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9
        )
        lr_scheduler = LambdaLR(
            optimizer=optimizer, lr_lambda=lambda step: rate(step, *example)
        )
        tmp = []
        # 执行 2 万步虚拟训练，记录每一步的学习率
        for step in range(20000):
            tmp.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            lr_scheduler.step()
        learning_rates.append(tmp)

    learning_rates = torch.tensor(learning_rates)

    # 允许 Altair 渲染超过 5000 行的数据集
    alt.data_transformers.disable_max_rows()

    opts_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "Learning Rate": learning_rates[warmup_idx, :],
                    "model_size:warmup": ["512:4000", "512:8000", "256:4000"][
                        warmup_idx
                    ],
                    "step": range(20000),
                }
            )
            for warmup_idx in [0, 1, 2]
        ]
    )

    return (
        alt.Chart(opts_data)
        .mark_line()
        .properties(width=600)
        .encode(
            x=alt.X("step", title="训练步数（step）"),
            y=alt.Y("Learning Rate", title="学习率"),
            color=alt.Color(
                r"model_size\:warmup:N",
                title="模型维度:预热步数",
            ),
        )
        .interactive()
    )


show_example(example_learning_schedule)


# %% [markdown]
# #### 深入解析：Adam + Noam 预热日程 vs. Pre-LN + AdamW
#
# 为什么上面的注释特别强调“必须使用这套学习率配置”？这与原论文采用的**后置层归一化（Post-LN）**结构直接相关：
#
# - 在原论文的 Post-LN 结构中，层归一化位于残差相加之后。理论与实验研究（[Xiong et al.,
#   2020](https://arxiv.org/abs/2002.04745)）表明，初始化阶段靠近输出层的参数梯度范数很大，
#   且不会随层数加深而衰减；若一开始就使用较大的学习率，前几百步更新极易引发激活值与梯度发散。因此
#   Post-LN 严重依赖这套线性升温、平方根衰减的 **Noam 学习率预热日程**，同时将 Adam 的 $\beta_2$ 设为
#   $0.98$（比默认的 $0.999$ 更快适应早期剧烈变化的二阶矩）。
# - 相反，当采用第一部分与 pi-tau 所用的**前置层归一化（Pre-LN）**结构（层归一化置于每个子层输入端，并在编码器/解码器栈末尾补一个最终
#   `LayerNorm`）时，残差主干保持畅通，初始化时的梯度范数处于良态区间。此时对于中小型模型与数据集（例如序列反转或 Multi30k
#   翻译实验），即使**省略预热阶段**，直接采用 **AdamW 优化器**（如 `lr=1e-3` 或
#   `1e-4`、`weight_decay=1e-4`，将权重衰减与自适应梯度更新分开计算）配合梯度裁剪
#   `clip_grad_norm_`，也能从第 1 步起稳定收敛。在大规模预训练中，“Pre-LN + AdamW + 短预热 +
#   余弦衰减”则成为了当今的主流配方。

# %% [markdown] id="7T1uD15VTsqK"
# ## 正则化
#
# ### 标签平滑
#
# 训练期间，我们采用取值为 $\epsilon_{ls}=0.1$ 的标签平滑
# [(文献)](https://arxiv.org/abs/1512.00567)。这会让模型学会保留适度的不确定性，
# 因此会令困惑度（Perplexity）有所变差，但能提升预测准确率与
# BLEU 分数。

# %% [markdown] id="kNoAVD8bTsqK"
#
# > 我们借助 KL 散度损失来实现标签平滑。不同于把目标设为非零即一的独热（one-hot）分布，我们将正确词元的概率质量设为
# > `confidence`（置信度），并把其余 `smoothing`（平滑）概率质量均匀分配到词表中的其他有效词元上。


# %% id="shU2GyiETsqK"
class LabelSmoothing(nn.Module):
    "实现标签平滑。"

    def __init__(self, size, padding_idx, smoothing=0.0):
        super(LabelSmoothing, self).__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())


# %% [markdown] id="jCxUrlUyTsqK"
#
# > 下面通过一个直观示例，看看概率质量是如何依据置信度分配给词表各位置的（注意第 0 列是填充符 `<blank>`，第 2
# > 行的目标本身也是填充符，它们的质量都被置零）。

# %% id="EZtKaaQNTsqK"
# 标签平滑分布可视化示例。


def example_label_smoothing():
    crit = LabelSmoothing(5, 0, 0.4)
    predict = torch.FloatTensor(
        [
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
            [0, 0.2, 0.7, 0.1, 0],
        ]
    )
    crit(x=predict.log(), target=torch.LongTensor([2, 1, 0, 3, 3]))
    LS_data = pd.concat(
        [
            pd.DataFrame(
                {
                    "target distribution": crit.true_dist[x, y].flatten(),
                    "columns": y,
                    "rows": x,
                }
            )
            for y in range(5)
            for x in range(5)
        ]
    )

    return (
        alt.Chart(LS_data)
        .mark_rect(color="Blue", opacity=1)
        .properties(height=200, width=200)
        .encode(
            alt.X("columns:O", title=None),
            alt.Y("rows:O", title=None),
            alt.Color(
                "target distribution:Q",
                scale=alt.Scale(scheme="viridis"),
                title="目标概率分布",
            ),
        )
        .interactive()
    )


show_example(example_label_smoothing)


# %% [markdown] id="CGM8J1veTsqK"
#
# > 一旦模型对某个预测选项变得过度自信，标签平滑实际上会开始反向惩罚模型，阻止输出对数几率（logits）无限推高。


# %% id="78EHzLP7TsqK"
def loss(x, crit):
    d = x + 3 * 1
    predict = torch.FloatTensor([[0, x / d, 1 / d, 1 / d, 1 / d]])
    return crit(predict.log(), torch.LongTensor([1])).data


def penalization_visualization():
    crit = LabelSmoothing(5, 0, 0.1)
    loss_data = pd.DataFrame(
        {
            "Loss": [loss(x, crit) for x in range(1, 100)],
            "Steps": list(range(99)),
        }
    ).astype("float")

    return (
        alt.Chart(loss_data)
        .mark_line()
        .properties(width=350)
        .encode(
            x=alt.X("Steps", title="预测置信度倍数"),
            y=alt.Y("Loss", title="KL 散度损失"),
        )
        .interactive()
    )


show_example(penalization_visualization)


# %% [markdown] id="67lUqeLXTsqK"
# # 第一个示例
#
# > 我们先用一个最简单的序列复制任务来检验整套代码能否跑通：给定来自小词表的一串随机输入符号，模型的目标是原样输出这串符号。
#
# #### 深入解析：用合成序列任务快速验证模型（复制与反转）
#
# 在动手训练大型语料之前，构造一个几秒钟就能收敛的合成任务是检验注意力掩码、位置编码与损失函数是否写对的最佳手段：
#
# - 在下面的**定长复制任务**中，词表大小 $V=11$（`0` 作为填充符，有效符号为 `1..10`），
#   每条随机序列长度为 10，且首位置固定为起始标记
#   `1`。由于源序列与目标序列完全相同，模型必须学会通过位置编码与交叉注意力按位对齐并复制每个符号。
# - 在 pi-tau 的**变长序列反转任务**中，输入为长度在 $8 \sim 16$ 之间随机变化的整数序列，目标序列则是将输入逆序排列并包裹在
#   `<START>` 与 `<END>` 标记之间。处理变长序列时，`DataLoader` 的 `collate_fn` 会调用
#   `pad_sequence(..., batch_first=True, padding_value=pad_idx)`，
#   将同一批次内的短序列自动填充到**该批次最长序列**的长度；当源序列与目标序列共用同一词表时，
#   还可以直接共享词嵌入矩阵以减少参数量，并在损失函数中忽略 `pad_idx` 位置。

# %% [markdown] id="jJa-89_pTsqK"
# ## 合成数据


# %% id="g1aTxeqqTsqK"
def data_gen(V, batch_size, nbatches, device="cpu"):
    "为源到目标的复制任务生成随机数据批次。"
    for i in range(nbatches):
        data = torch.randint(1, V, size=(batch_size, 10), device=device)
        data[:, 0] = 1
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()
        yield Batch(src, tgt, 0)


# %% [markdown] id="XTXwD9hUTsqK"
# ## 损失计算


# %% id="3J8EJm87TsqK"
class SimpleLossCompute:
    "简单的损失计算与归一化函数。"

    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y, norm):
        x = self.generator(x)
        sloss = (
            self.criterion(
                x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)
            )
            / norm
        )
        return sloss.data * norm, sloss


# %% [markdown] id="eDAI7ELUTsqL"
# ## 贪心解码


# %% [markdown] id="LFkWakplTsqL" tags=[]
# > 为了简洁起见，下面的代码使用贪心解码来逐步预测输出序列。
# %% id="N2UOpnT3bIyU"
def greedy_decode(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask)
    ys = torch.zeros(1, 1).fill_(start_symbol).type_as(src.data)
    for i in range(max_len - 1):
        out = model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        ys = torch.cat(
            [ys, torch.zeros(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )
    return ys


# %% id="qgIZ2yEtdYwe" tags=[]
# 训练并测试简单的序列复制任务。


def example_simple_model():
    V = 11
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2)
    criterion = LabelSmoothing(size=V, padding_idx=0, smoothing=0.0).to(device)
    model = make_model(V, V, N=2).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.5, betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, model_size=model.src_embed[0].d_model, factor=1.0, warmup=200
        ),
    )

    batch_size = 80
    for epoch in range(20):
        model.train()
        run_epoch(
            data_gen(V, batch_size, 20, device=device),
            model,
            SimpleLossCompute(model.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train",
        )
        model.eval()
        run_epoch(
            data_gen(V, batch_size, 5, device=device),
            model,
            SimpleLossCompute(model.generator, criterion),
            DummyOptimizer(),
            DummyScheduler(),
            mode="eval",
        )[0]

    model.eval()
    src = torch.LongTensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]).to(device)
    max_len = src.shape[1]
    src_mask = torch.ones(1, 1, max_len, device=device)
    print(
        greedy_decode(
            model, src, src_mask, max_len=max_len, start_symbol=0
        ).cpu()
    )


execute_example(example_simple_model)


# %% [markdown] id="OpuQv2GsTsqL"
# # 第三部分：真实世界示例
#
# > 现在我们转向真实世界中的 Multi30k 德语-英语机器翻译任务。这个数据集比原论文使用的 WMT 数据集小得多（训练集约 29,000
# > 个句对），但足以完整展示整套翻译系统——即使用一个中等规模的 Transformer（例如 4 到 6 层、约千万级参数），在单张现代 GPU
# > 甚至笔记本电脑上只需几分钟到二十分钟就能训练出相当通顺的译文。我们同时保留了多 GPU 分布式数据并行（DDP）训练代码，方便在多卡环境下加速运行。

# %% [markdown] id="8y9dpfolTsqL" tags=[]
# ## 数据加载
#
# > 我们使用 spaCy 对德语和英语文本分词，并基于全量语料构建源语言与目标语言词表。
#
# > **环境现代化说明：修复 `torchtext.datasets.Multi30k` 下载报错与 PyTorch 2.x 兼容问题**
# >
# > 原版代码依赖 `torchtext.datasets.Multi30k` 加载数据，但在如今的环境中直接运行会遇到两重阻碍：
# >
# > 1. **测试集源站失效导致解码崩溃**：旧版 `torchtext` 硬编码了英国谢菲尔德大学服务器
# >    （`quest.dcs.shef.ac.uk`）的测试集压缩包地址。该地址早已下线并返回异常响应，导致遍历
# >    `train + val + test` 时抛出经典的
# >    `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80`（参见社区常见反馈
# >    `mcxiaoxiao/annotated-transformer-Chinese#1`）。
# > 2. **`torchtext` 已停止维护**：自 PyTorch 2.4 起，`torchtext` 与旧版 `torchdata`
# >    已正式退役，现代 Google Colab 默认环境也不再预装这两个库。
# >
# > 为彻底解决上述问题，我们在下方直接内置了一个约 40 行的纯 Python `Vocab` 类（完整兼容原版
# > `vocab[token]`、`vocab(tokens)`、`lookup_tokens`、`get_stoi`、`get_itos` 与
# > `set_default_index` 接口），并直接从 Multi30k 官方仓库读取 UTF-8 编码的 `.gz` 原始语料（缓存于
# > `.data/multi30k/`），无需安装 `torchtext` 即可稳定加载 `train`、`valid`、`test` 全部三个划分。


# %%
class Vocab:
    """兼容 torchtext.vocab 接口的轻量级纯 Python 词表类。"""

    def __init__(self, itos, default_index=None):
        self.itos = list(itos)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}
        self.default_index = default_index

    def __len__(self):
        return len(self.itos)

    def __contains__(self, token):
        return token in self.stoi

    def __getitem__(self, token):
        if token in self.stoi:
            return self.stoi[token]
        if self.default_index is not None:
            return self.default_index
        raise KeyError(token)

    def __call__(self, tokens):
        return [self[tok] for tok in tokens]

    def lookup_token(self, index):
        return self.itos[int(index)]

    def lookup_tokens(self, indices):
        return [self.itos[int(idx)] for idx in indices]

    def get_stoi(self):
        return self.stoi

    def get_itos(self):
        return self.itos

    def set_default_index(self, index):
        self.default_index = index

    def get_default_index(self):
        return self.default_index


def build_vocab_from_iterator(
    iterator, min_freq=1, specials=None, special_first=True
):
    """从词元序列迭代器构建 Vocab 词表。"""
    counter = Counter()
    for tokens in iterator:
        counter.update(tokens)

    specials = list(specials) if specials is not None else []
    special_set = set(specials)
    sorted_tokens = [
        tok
        for tok, freq in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        )
        if freq >= min_freq and tok not in special_set
    ]
    itos = (
        specials + sorted_tokens if special_first else sorted_tokens + specials
    )
    return Vocab(itos)


MULTI30K_BASE_URL = (
    "https://raw.githubusercontent.com/multi30k/dataset/"
    "master/data/task1/raw/"
)
MULTI30K_SPLITS = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test_2016_flickr",
}


def _download_multi30k_gz(filename, root=".data/multi30k"):
    os.makedirs(root, exist_ok=True)
    local_path = os.path.join(root, filename)
    if not exists(local_path):
        url = MULTI30K_BASE_URL + filename
        tmp_path = local_path + ".tmp"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, local_path)
    return local_path


def _read_gz_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def load_multi30k(
    split=("train", "valid", "test"),
    language_pair=("de", "en"),
    root=".data/multi30k",
):
    """直接从 Multi30k 官方仓库下载并读取 UTF-8 平行语料。"""
    src_lang, tgt_lang = language_pair
    if isinstance(split, str):
        prefix = MULTI30K_SPLITS[split]
        src_path = _download_multi30k_gz(f"{prefix}.{src_lang}.gz", root=root)
        tgt_path = _download_multi30k_gz(f"{prefix}.{tgt_lang}.gz", root=root)
        src_lines = _read_gz_lines(src_path)
        tgt_lines = _read_gz_lines(tgt_path)
        assert len(src_lines) == len(tgt_lines), (
            f"Mismatched line counts in {split}: "
            f"{len(src_lines)} vs {len(tgt_lines)}"
        )
        return list(zip(src_lines, tgt_lines))

    return tuple(
        load_multi30k(split=s, language_pair=language_pair, root=root)
        for s in split
    )


# %%
# 加载 spaCy 分词模型；若本地尚未安装则自动下载


def load_tokenizers():
    try:
        spacy_de = spacy.load("de_core_news_sm")
    except OSError:
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", "de_core_news_sm"],
            check=True,
        )
        spacy_de = spacy.load("de_core_news_sm")

    try:
        spacy_en = spacy.load("en_core_web_sm")
    except OSError:
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
            check=True,
        )
        spacy_en = spacy.load("en_core_web_sm")

    return spacy_de, spacy_en


# %% id="t4BszXXJTsqL" tags=[]
def tokenize(text, tokenizer):
    return [tok.text for tok in tokenizer.tokenizer(text)]


def yield_tokens(data_iter, tokenizer, index):
    for from_to_tuple in data_iter:
        yield tokenizer(from_to_tuple[index])


# %% id="jU3kVlV5okC-" tags=[]
def build_vocabulary(spacy_de, spacy_en):
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    def tokenize_en(text):
        return tokenize(text, spacy_en)

    train, val, test = load_multi30k(language_pair=("de", "en"))
    all_data = train + val + test

    print("Building German Vocabulary ...")
    vocab_src = build_vocab_from_iterator(
        yield_tokens(all_data, tokenize_de, index=0),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    print("Building English Vocabulary ...")
    vocab_tgt = build_vocab_from_iterator(
        yield_tokens(all_data, tokenize_en, index=1),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt


def load_vocab(spacy_de, spacy_en, vocab_path="vocab.pt"):
    if not exists(vocab_path):
        vocab_src, vocab_tgt = build_vocabulary(spacy_de, spacy_en)
        torch.save((vocab_src, vocab_tgt), vocab_path)
    else:
        vocab_src, vocab_tgt = torch.load(vocab_path, weights_only=False)
    print("Finished.\nVocabulary sizes:")
    print(len(vocab_src))
    print(len(vocab_tgt))
    return vocab_src, vocab_tgt


if is_interactive_notebook():
    # 供脚本后续部分复用的全局变量
    spacy_de, spacy_en = show_example(load_tokenizers)
    vocab_src, vocab_tgt = show_example(load_vocab, args=[spacy_de, spacy_en])


# %% [markdown] id="-l-TFwzfTsqL"
#
# > 批次划分方式对训练速度影响极大。我们希望每个批次划分得尽可能均匀，把填充（padding）降到最低。下面先定义标准的数据整理函数与
# > `DataLoader`，随后我们还会深入展示如何利用按长度分桶的 `BatchSampler` 大幅削减冗余填充。

# %% [markdown] id="kDEj-hCgokC-" tags=[] jp-MarkdownHeadingCollapsed=true
# ## 迭代器


# %% id="wGsIHFgOokC_" tags=[]
def collate_batch(
    batch,
    src_pipeline,
    tgt_pipeline,
    src_vocab,
    tgt_vocab,
    device,
    max_padding=128,
    pad_id=2,
):
    bs_id = torch.tensor([0], device=device)  # <s> 词元 ID
    eos_id = torch.tensor([1], device=device)  # </s> 词元 ID
    src_list, tgt_list = [], []
    for _src, _tgt in batch:
        processed_src = torch.cat(
            [
                bs_id,
                torch.tensor(
                    src_vocab(src_pipeline(_src)),
                    dtype=torch.int64,
                    device=device,
                ),
                eos_id,
            ],
            0,
        )
        processed_tgt = torch.cat(
            [
                bs_id,
                torch.tensor(
                    tgt_vocab(tgt_pipeline(_tgt)),
                    dtype=torch.int64,
                    device=device,
                ),
                eos_id,
            ],
            0,
        )
        if len(processed_src) > max_padding:
            processed_src = torch.cat(
                [processed_src[: max_padding - 1], eos_id], 0
            )
        if len(processed_tgt) > max_padding:
            processed_tgt = torch.cat(
                [processed_tgt[: max_padding - 1], eos_id], 0
            )
        src_list.append(
            pad(
                processed_src,
                (0, max_padding - len(processed_src)),
                value=pad_id,
            )
        )
        tgt_list.append(
            pad(
                processed_tgt,
                (0, max_padding - len(processed_tgt)),
                value=pad_id,
            )
        )

    src = torch.stack(src_list)
    tgt = torch.stack(tgt_list)
    return (src, tgt)


# %% id="ka2Ce_WIokC_" tags=[]
def create_dataloaders(
    device,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    batch_size=12000,
    max_padding=128,
    is_distributed=True,
):
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    def tokenize_en(text):
        return tokenize(text, spacy_en)

    def collate_fn(batch):
        return collate_batch(
            batch,
            tokenize_de,
            tokenize_en,
            vocab_src,
            vocab_tgt,
            device,
            max_padding=max_padding,
            pad_id=vocab_src.get_stoi()["<blank>"],
        )

    train_map, valid_map, _ = load_multi30k(language_pair=("de", "en"))

    train_sampler = DistributedSampler(train_map) if is_distributed else None
    valid_sampler = DistributedSampler(valid_map) if is_distributed else None

    train_dataloader = DataLoader(
        train_map,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    valid_dataloader = DataLoader(
        valid_map,
        batch_size=batch_size,
        shuffle=(valid_sampler is None),
        sampler=valid_sampler,
        collate_fn=collate_fn,
    )
    return train_dataloader, valid_dataloader


# %% [markdown]
# #### 深入解析：按序列长度分桶采样（Batching by Length）
#
# 上面的 `collate_batch` 将所有句子统一填充到固定长度 `max_padding`。即便改用
# `torch.nn.utils.rnn.pad_sequence` 动态填充到**当前批次内最长句子**的长度，如果直接随机打乱采样，一个包含 40
# 词长句的批次也会迫使同批所有 8 词短句补齐 32 个 `<blank>` 填充位——由于自注意力计算量与序列长度的平方
# $O(T^2)$ 成正比，这些无效填充词元会白白消耗大量显存与算力。
#
# 要在不牺牲随机性的前提下把填充量压到最低，我们可以采用 pi-tau 设计的**候选池排序采样器（`BatchSampler`）**：
#
# 1. 初始化时传入数据集中每条源序列的长度列表 `lengths` 与目标批次大小 `batch_size`。
# 2. 每轮迭代开始时，先将全部样本索引随机打乱（`random.shuffle(indices)`），随后每次截取大小为
#    `100 * batch_size` 的候选池（`pool`），仅在**池内按序列长度排序**，再按 `batch_size`
#    顺序切分出紧凑的批次。
# 3. 为什么不直接对整个数据集全局排序？因为全局排序会让每个轮次的批次组合一成不变，损害随机梯度下降的泛化效果
#    （理想情况下还可以把池内切好的批次顺序再打乱一次）；而
#    $100 \times$ 批次大小的滑动候选池既保证了每轮跨池重新混洗，又让同一批次内的句子长度高度接近。实现 `__len__`
#    方法后，外部依然可以直接调用 `len(dataloader)`。
#
# 初始化 `DataLoader` 时，只需传入 `batch_sampler=BatchSampler(lengths, batch_size)`
# （替代原有的 `batch_size`、`shuffle` 与 `drop_last` 参数）。下面我们在 Multi30k
# 训练集上实测每条序列的平均填充词元数，直观对比随机分批与按长度分桶的差距：


# %%
class BatchSampler:
    """基于候选池长度排序的批次采样器（源自 pi-tau）。"""

    def __init__(self, lengths, batch_size):
        self.lengths = lengths
        self.batch_size = batch_size

    def __iter__(self):
        size = len(self.lengths)
        indices = list(range(size))
        random.shuffle(indices)

        step = 100 * self.batch_size
        for i in range(0, size, step):
            pool_end = i + step
            pool = indices[i:pool_end]
            pool = sorted(pool, key=lambda x: self.lengths[x])
            for j in range(0, len(pool), self.batch_size):
                batch_end = j + self.batch_size
                if batch_end > len(pool):
                    break
                yield pool[j:batch_end]

    def __len__(self):
        step = 100 * self.batch_size
        size = len(self.lengths)
        return sum(
            min(step, size - i) // self.batch_size
            for i in range(0, size, step)
        )


def example_length_batching(
    vocab_src, vocab_tgt, spacy_de, spacy_en, batch_size=128
):
    """在 Multi30k 训练集上对比随机分批与按长度分桶的平均填充词元数。"""
    train_data = load_multi30k(split="train", language_pair=("de", "en"))
    pad_idx = vocab_src["<blank>"]
    bos_idx = vocab_tgt["<s>"]
    eos_idx = vocab_tgt["</s>"]

    encoded_pairs = [
        (
            torch.tensor(
                vocab_src(tokenize(src, spacy_de)), dtype=torch.int64
            ),
            torch.tensor(
                [bos_idx] + vocab_tgt(tokenize(tgt, spacy_en)) + [eos_idx],
                dtype=torch.int64,
            ),
        )
        for src, tgt in train_data
        if src and tgt
    ]
    # 使用源句字符长度作为词元长度的高效近似指标（与 pi-tau 一致）
    lengths = [len(src) for src, tgt in train_data if src and tgt]

    def dynamic_collate(batch):
        srcs = pad_sequence(
            [s for s, _ in batch], batch_first=True, padding_value=pad_idx
        )
        tgts = pad_sequence(
            [t for _, t in batch], batch_first=True, padding_value=pad_idx
        )
        return srcs, tgts

    rng_state = random.getstate()
    random.seed(42)
    torch.manual_seed(42)

    random_loader = DataLoader(
        dataset=encoded_pairs,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=dynamic_collate,
    )
    avg_pad_random = float(
        sum((x == pad_idx).sum().item() / x.shape[0] for x, _ in random_loader)
        / len(random_loader)
    )

    bucket_loader = DataLoader(
        dataset=encoded_pairs,
        batch_sampler=BatchSampler(lengths, batch_size),
        collate_fn=dynamic_collate,
    )
    avg_pad_bucketed = float(
        sum((x == pad_idx).sum().item() / x.shape[0] for x, _ in bucket_loader)
        / len(bucket_loader)
    )
    random.setstate(rng_state)

    print(
        f"Average padding tokens / sequence (random batching):   "
        f"{avg_pad_random:.2f}"
    )
    print(
        f"Average padding tokens / sequence (length-bucketed):   "
        f"{avg_pad_bucketed:.2f}"
    )
    return avg_pad_random, avg_pad_bucketed


if is_interactive_notebook():
    show_example(
        example_length_batching,
        args=[vocab_src, vocab_tgt, spacy_de, spacy_en],
    )


# %% [markdown] id="90qM8RzCTsqM"
# ## 训练系统


# %%
def train_worker(
    gpu,
    ngpus_per_node,
    vocab_src,
    vocab_tgt,
    spacy_de,
    spacy_en,
    config,
    is_distributed=False,
):
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{gpu}" if use_cuda else "cpu")
    print(f"Train worker process using device: {device}", flush=True)
    if use_cuda:
        torch.cuda.set_device(gpu)

    pad_idx = vocab_tgt["<blank>"]
    d_model = 512
    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.to(device)
    module = model
    is_main_process = True
    if is_distributed and use_cuda:
        dist.init_process_group(
            "nccl", init_method="env://", rank=gpu, world_size=ngpus_per_node
        )
        model = DDP(model, device_ids=[gpu])
        module = model.module
        is_main_process = gpu == 0

    criterion = LabelSmoothing(
        size=len(vocab_tgt), padding_idx=pad_idx, smoothing=0.1
    )
    criterion.to(device)

    train_dataloader, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=config["batch_size"] // max(1, ngpus_per_node),
        max_padding=config["max_padding"],
        is_distributed=(is_distributed and use_cuda),
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["base_lr"], betas=(0.9, 0.98), eps=1e-9
    )
    lr_scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step, d_model, factor=1, warmup=config["warmup"]
        ),
    )
    train_state = TrainState()

    for epoch in range(config["num_epochs"]):
        if is_distributed and use_cuda:
            train_dataloader.sampler.set_epoch(epoch)
            valid_dataloader.sampler.set_epoch(epoch)

        model.train()
        print(f"[{device}] Epoch {epoch} Training ====", flush=True)
        _, train_state = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in train_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            optimizer,
            lr_scheduler,
            mode="train+log",
            accum_iter=config["accum_iter"],
            train_state=train_state,
        )

        if GPUtil is not None and use_cuda:
            try:
                GPUtil.showUtilization()
            except Exception:
                pass
        if is_main_process:
            file_path = "%s%.2d.pt" % (config["file_prefix"], epoch)
            torch.save(module.state_dict(), file_path)
        if use_cuda:
            torch.cuda.empty_cache()

        print(f"[{device}] Epoch {epoch} Validation ====", flush=True)
        model.eval()
        sloss = run_epoch(
            (Batch(b[0], b[1], pad_idx) for b in valid_dataloader),
            model,
            SimpleLossCompute(module.generator, criterion),
            DummyOptimizer(),
            DummyScheduler(),
            mode="eval",
        )
        print(sloss)
        if use_cuda:
            torch.cuda.empty_cache()

    if is_main_process:
        file_path = "%sfinal.pt" % config["file_prefix"]
        torch.save(module.state_dict(), file_path)


# %% tags=[]
def train_distributed_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    from the_annotated_transformer import train_worker

    ngpus = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {ngpus}")
    print("Spawning training processes ...")
    mp.spawn(
        train_worker,
        nprocs=ngpus,
        args=(ngpus, vocab_src, vocab_tgt, spacy_de, spacy_en, config, True),
    )


def train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if config["distributed"] and torch.cuda.device_count() > 1:
        train_distributed_model(
            vocab_src, vocab_tgt, spacy_de, spacy_en, config
        )
    else:
        train_worker(
            0, 1, vocab_src, vocab_tgt, spacy_de, spacy_en, config, False
        )


def load_trained_model():
    config = {
        "batch_size": 32,
        "distributed": False,
        "num_epochs": 8,
        "accum_iter": 10,
        "base_lr": 1.0,
        "max_padding": 72,
        "warmup": 3000,
        "file_prefix": "multi30k_model_",
    }
    model_path = "multi30k_model_final.pt"
    if not exists(model_path):
        train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)

    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.load_state_dict(
        torch.load("multi30k_model_final.pt", map_location=torch.device("cpu"))
    )
    return model


if is_interactive_notebook():
    model = load_trained_model()


# %% [markdown] id="RZK_VjDPTsqN"
#
# > 模型训练完成后，我们就可以解码生成译文了。由于 Multi30k 数据集规模适中、领域集中，仅靠简单的贪心解码就能在验证集上得到相当准确的翻译结果。

# %% [markdown] id="L50i0iEXTsqN"
# # 附加组件：BPE、搜索与模型权重平均

# %% [markdown] id="NBx1C2_NTsqN"
#
# > 到这里，我们已经涵盖了 Transformer 模型本身的核心实现。还有四个外围扩展组件没有在上面直接展开，它们在
# > [OpenNMT-py](https://github.com/opennmt/opennmt-py) 中均有完整实现：

# %% [markdown] id="UpqV1mWnTsqN"
#
# > 1) **字节对编码（BPE）/ 词片（WordPiece）**：我们可以借助子词切分库先将语料预处理为子词（subword）单元，例如 Rico
# > Sennrich 的 [subword-nmt](https://github.com/rsennrich/subword-nmt)
# > 实现。经过子词切分后，训练数据会变成下面这种形态（既能控制词表规模，又能消除生僻复合词带来的 `<unk>` 未知词元）：

# %% [markdown] id="hwJ_9J0BTsqN"
# ▁Die ▁Protokoll datei ▁kann ▁ heimlich ▁per ▁E - Mail ▁oder ▁FTP
# ▁an ▁einen ▁bestimmte n ▁Empfänger ▁gesendet ▁werden .

# %% [markdown] id="9HwejYkpTsqN"
#
# > 2) **共享词嵌入（Shared Embeddings）**：当使用 BPE 构建源语言与目标语言的共享词表时，
# > 可以在源语言词嵌入、目标语言词嵌入以及输出生成器的线性投影层之间直接绑定同一份权重矩阵。理论依据参见
# > [(Press & Wolf, 2016)](https://arxiv.org/abs/1608.05859)。在本模型中只需两行赋值即可开启
# > （此处修正了原版代码中 `tgt_embeddings` 与 `generator.lut` 的属性名笔误）：

# %% id="tb3j3CYLTsqN" tags=[]
if False:
    model.src_embed[0].lut.weight = model.tgt_embed[0].lut.weight
    model.generator.proj.weight = model.tgt_embed[0].lut.weight


# %% [markdown] id="xDKJsSwRTsqN"
#
# > 3) **束搜索（Beam Search）**：贪心解码每一步只保留概率最高的那一个词元，容易陷入局部次优；束搜索则在每一步同时维护对数概率最高的
# > $k$ 条候选前缀序列，并结合长度惩罚挑选全局最优译文。其状态维护细节略显繁琐，完整 PyTorch 实现可参考
# > [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py/)。

# %% [markdown] id="wf3vVYGZTsqN"
#
# > 4) **模型权重平均（Model Averaging）**：原论文将训练末尾保存的最后 $k$
# > 个检查点权重求平均，以接近零推理开销获得类似模型集成（Ensemble）的增益。如果我们手头保存了多个检查点模型，可以在训练结束后按如下方式合并参数：


# %% id="hAFEa78JokDB"
def average(model, models):
    "将多个检查点模型的参数求平均并写入目标 model。"
    with torch.no_grad():
        for ps in zip(*[m.parameters() for m in [model] + models]):
            ps[0].copy_(torch.stack(ps[1:]).sum(dim=0) / len(ps[1:]))


# %% [markdown] id="Kz5BYJ9sTsqO"
# # 实验结果
#
# 在 WMT 2014 英语到德语翻译任务上，大型 Transformer 模型（表 2 中的 Transformer (big)）
# 比此前报道的最佳模型（包括集成模型）高出
# 2.0 个 BLEU 以上，创下了 28.4 的全新最高 BLEU 记录。该模型的参数配置列于表 3 最后一行，在 8 张 P100 GPU 上共训练了
# 3.5 天。即便是我们的基础模型（Base），也以远低于任何竞争模型的训练成本，超越了此前发表的所有单模型与集成模型。
#
# 在 WMT 2014 英语到法语翻译任务上，我们的大模型取得了 41.0 的 BLEU 分数，在不到此前最优模型 $1/4$
# 训练算力的消耗下，超越了以往发表的全部单模型。用于英语到法语训练的 Transformer (big) 采用的丢弃率为
# $P_{\text{drop}} = 0.1$（而非英德任务中的 $0.3$）。

# %% [markdown]
# ![](images/results.png)

# %% [markdown] id="cPcnsHvQTsqO"
#
# > 加上前一节介绍的几项附加组件后，OpenNMT-py 的复现版本在 WMT 英德任务上达到了 26.9 BLEU。下面我们加载刚刚在 Multi30k
# > 上训练好的模型参数，抽样检查它在验证集上的真实德译英输出。

# %%
# 加载验证集数据与已训练模型，输出真实翻译对比


# %%
def check_outputs(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples=15,
    pad_idx=2,
    eos_string="</s>",
):
    results = [()] * n_examples
    device = next(model.parameters()).device
    data_iter = iter(valid_dataloader)
    for idx in range(n_examples):
        print("\nExample %d ========\n" % idx)
        try:
            b = next(data_iter)
        except StopIteration:
            data_iter = iter(valid_dataloader)
            b = next(data_iter)
        rb = Batch(b[0].to(device), b[1].to(device), pad_idx)

        src_tokens = [
            vocab_src.get_itos()[x] for x in rb.src[0] if x != pad_idx
        ]
        tgt_tokens = [
            vocab_tgt.get_itos()[x] for x in rb.tgt[0] if x != pad_idx
        ]

        print(
            "Source Text (Input)        : "
            + " ".join(src_tokens).replace("\n", "")
        )
        print(
            "Target Text (Ground Truth) : "
            + " ".join(tgt_tokens).replace("\n", "")
        )
        model_out = greedy_decode(model, rb.src, rb.src_mask, 72, 0)[0]
        raw_out = " ".join(
            [vocab_tgt.get_itos()[x] for x in model_out if x != pad_idx]
        )
        prefix = raw_out.split(eos_string, 1)[0].rstrip()
        model_txt = (prefix + " " + eos_string).strip()
        print("Model Output               : " + model_txt.replace("\n", ""))
        results[idx] = (rb, src_tokens, tgt_tokens, model_out, model_txt)
    return results


def run_model_example(n_examples=5):
    print("Preparing Data ...")
    _, valid_dataloader = create_dataloaders(
        torch.device("cpu"),
        vocab_src,
        vocab_tgt,
        spacy_de,
        spacy_en,
        batch_size=1,
        is_distributed=False,
    )

    print("Loading Trained Model ...")

    model = make_model(len(vocab_src), len(vocab_tgt), N=6)
    model.load_state_dict(
        torch.load("multi30k_model_final.pt", map_location=torch.device("cpu"))
    )
    model.eval()

    print("Checking Model Outputs:")
    example_data = check_outputs(
        valid_dataloader, model, vocab_src, vocab_tgt, n_examples=n_examples
    )
    return model, example_data


execute_example(run_model_example)


# %% [markdown] id="0ZkkNTKLTsqO"
# ## 注意力可视化
#
# > 即使仅使用贪心解码器，译文质量也已经相当可观。我们可以进一步把各层、各注意力头的权重矩阵可视化出来，观察编码器与解码器内部每一层究竟在关注哪些词元。


# %%
def mtx2df(m, max_row, max_col, row_tokens, col_tokens):
    "将稠密注意力矩阵转换为带有行列词元标签的 DataFrame。"
    return pd.DataFrame(
        [
            (
                r,
                c,
                float(m[r, c]),
                "%.3d %s"
                % (r, row_tokens[r] if len(row_tokens) > r else "<blank>"),
                "%.3d %s"
                % (c, col_tokens[c] if len(col_tokens) > c else "<blank>"),
            )
            for r in range(m.shape[0])
            for c in range(m.shape[1])
            if r < max_row and c < max_col
        ],
        columns=["row", "column", "value", "row_token", "col_token"],
    )


def attn_map(
    attn, layer, head, row_tokens, col_tokens, max_row=None, max_col=None
):
    alt.data_transformers.disable_max_rows()
    if max_row is None:
        max_row = len(row_tokens)
    if max_col is None:
        max_col = len(col_tokens)
    df = mtx2df(
        attn[0, head].data,
        max_row,
        max_col,
        row_tokens,
        col_tokens,
    )
    return (
        alt.Chart(data=df)
        .mark_rect()
        .encode(
            x=alt.X("col_token", axis=alt.Axis(title="")),
            y=alt.Y("row_token", axis=alt.Axis(title="")),
            color="value",
            tooltip=["row", "column", "value", "row_token", "col_token"],
        )
        .properties(height=400, width=400)
        .interactive()
    )


# %% tags=[]
def get_encoder(model, layer):
    return model.encoder.layers[layer].self_attn.attn


def get_decoder_self(model, layer):
    return model.decoder.layers[layer].self_attn.attn


def get_decoder_src(model, layer):
    return model.decoder.layers[layer].src_attn.attn


def visualize_layer(model, layer, getter_fn, ntokens, row_tokens, col_tokens):
    attn = getter_fn(model, layer)
    n_heads = attn.shape[1]
    max_r = min(ntokens, len(row_tokens), attn.shape[-2])
    max_c = min(ntokens, len(col_tokens), attn.shape[-1])
    charts = [
        attn_map(
            attn,
            0,
            h,
            row_tokens=row_tokens,
            col_tokens=col_tokens,
            max_row=max_r,
            max_col=max_c,
        )
        for h in range(n_heads)
    ]
    assert n_heads == 8
    return alt.vconcat(
        charts[0]
        # | charts[1]
        | charts[2]
        # | charts[3]
        | charts[4]
        # | charts[5]
        | charts[6]
        # | charts[7]
        # 层号从 1 开始显示
    ).properties(title="第 %d 层" % (layer + 1))


def extract_decoded_tokens(example):
    "从 check_outputs 的返回元组中提取解码生成的目标词元序列（截至 </s>）。"
    decoded = example[4].split()
    return decoded if decoded else example[2]


# %% [markdown]
# ## 编码器自注意力


# %% tags=[]
def viz_encoder_self():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[len(example_data) - 1]
    src_tokens = example[1]

    layer_viz = [
        visualize_layer(
            model,
            layer,
            get_encoder,
            len(src_tokens),
            src_tokens,
            src_tokens,
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        # & layer_viz[1]
        & layer_viz[2]
        # & layer_viz[3]
        & layer_viz[4]
        # & layer_viz[5]
    )


show_example(viz_encoder_self)


# %% [markdown]
# ## 解码器自注意力


# %% tags=[]
def viz_decoder_self():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[len(example_data) - 1]
    tgt_tokens = extract_decoded_tokens(example)

    layer_viz = [
        visualize_layer(
            model,
            layer,
            get_decoder_self,
            len(tgt_tokens),
            tgt_tokens,
            tgt_tokens,
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        & layer_viz[1]
        & layer_viz[2]
        & layer_viz[3]
        & layer_viz[4]
        & layer_viz[5]
    )


show_example(viz_decoder_self)


# %% [markdown]
# ## 解码器交叉注意力


# %% tags=[]
def viz_decoder_src():
    model, example_data = run_model_example(n_examples=1)
    example = example_data[len(example_data) - 1]
    src_tokens = example[1]
    tgt_tokens = extract_decoded_tokens(example)

    layer_viz = [
        visualize_layer(
            model,
            layer,
            get_decoder_src,
            max(len(tgt_tokens), len(src_tokens)),
            tgt_tokens,
            src_tokens,
        )
        for layer in range(6)
    ]
    return alt.hconcat(
        layer_viz[0]
        & layer_viz[1]
        & layer_viz[2]
        & layer_viz[3]
        & layer_viz[4]
        & layer_viz[5]
    )


show_example(viz_decoder_src)


# %% [markdown]
# ## 架构延伸：仅编码器（BERT / ViT）、仅解码器（GPT）与编码器-解码器
#
# 原论文针对机器翻译设计了完整的**编码器-解码器（Encoder-Decoder）**架构，而在随后的演进中，
# 单独抽取其中一半构建的模型同样成为了现代深度学习的基石。结合
# pi-tau 的架构总结，我们可以从表示交互的角度清晰对比这三类变体：
#
# 1. **仅编码器架构（Encoder-only，如 BERT、ViT）**：当任务无需自回归生成变长序列，
#    而是要为整个输入提取双向上下文表示时，只需保留编码器栈并去掉因果掩码。例如
#    **BERT** 让每个词元在每一层同时关注上下文中的所有位置，适用于文本分类、序列标注与语义匹配；**Vision Transformer
#    (ViT)** 则将图像切分为固定大小的图块（patch），经线性投影并加上位置编码后当作词元序列送入编码器，直接迁移到视觉表示学习。
# 2. **仅解码器架构（Decoder-only，如 GPT 系列与现代大语言模型）**：将输入提示词（Prompt）
#    与生成文本拼接在同一条序列中，全程仅使用带因果掩码的自注意力层做自回归预测，结构极度规整且易于扩展。
# 3. **为什么仅解码器架构在通用生成任务上极具优势？** 回顾标准的编码器-解码器结构，无论解码器处于第 1 层还是第 $N$
#    层，它的交叉注意力子层始终只能查询**编码器最后一层的顶层输出表示**——浅层解码器无法直接读取编码器浅层保留的词法或局部细节（除非像
#    U-Net 那样在同层编码器与解码器之间建立逐层连接，或把编码器各层输出拼接降维后再传入解码器）。
#    相比之下，在**仅解码器（Decoder-only）**架构中，输入与输出共享同一条深度处理流：在第
#    $l$ 层自注意力中，生成词元直接查询同层输入词元的键值表示。也就是说，
#    **仅解码器模型允许生成端在从底层局部特征到顶层抽象语义的每一个抽象层级上，直接关注输入序列的对应表示**。

# %% [markdown] id="nSseuCcATsqO"
# # 结语
#
# 希望这份代码与详注能对未来的研究与实践有所助益。如果遇到任何问题，欢迎随时交流反馈。
#
# 致礼，
# Sasha Rush、Austin Huang、Suraj Subramanian、Jonathan Sum、Khalid Almubarak、
# Stella Biderman
#
# ---
#
# > **中文融合版致谢与延伸阅读**
# >
# > 本文在哈佛 NLP 团队 *The Annotated Transformer*
# > [(原文链接)](http://nlp.seas.harvard.edu/annotated-transformer/)
# > 的基础上，深度融合了 pi-tau *An Even More Annotated Transformer*
# > [(原文链接)](https://pi-tau.github.io/posts/transformer/)
# > 的架构推导、掩码细节与按长度分桶采样技巧，并针对 PyTorch 2.x 与现代 Colab 环境完成了无
# > `torchtext` 现代化适配。文中引用的核心文献汇总如下：
# >
# > - **Transformer 原论文**：Ashish Vaswani et al., *Attention Is All You Need*
# >   [(2017)](https://arxiv.org/abs/1706.03762)
# > - **前置与后置层归一化分析**：Ruibin Xiong et al., *On Layer Normalization
# >   in the Transformer Architecture*
# >   [(2020)](https://arxiv.org/abs/2002.04745)
# > - **输入与输出词嵌入权重共享**：Ofir Press & Lior Wolf, *Using the Output
# >   Embedding to Improve Language Models*
# >   [(2016)](https://arxiv.org/abs/1608.05859)
# > - **标签平滑正则化**：Christian Szegedy et al., *Rethinking the Inception
# >   Architecture for Computer Vision*
# >   [(2015)](https://arxiv.org/abs/1512.00567)
# > - **语音序列中的卷积前馈块**：Yi Ren et al., *FastSpeech: Fast, Robust and
# >   Controllable Text to Speech* [(2019)](https://arxiv.org/abs/1905.09263)
