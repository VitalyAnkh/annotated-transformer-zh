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
# * *深度解析融合：[An Even More Annotated Transformer][pitau-post]
#   （[pi-tau](https://github.com/pi-tau/transformer)，2023）。*
# * *中文融合与 PyTorch 2.x 现代化修订版（2026）。*
#
# 过去<s>一年</s>好几年里，大家一直在讨论 Transformer。本文用逐行写代码的方式带读原论文：
# 为了顺着代码把逻辑讲清楚，我们调整并删减了原论文的部分章节，并在关键位置补上了批注。
# 在此基础上，这份中文版还把 pi-tau 博客里关于架构设计动机、数学推导和代码实现细节的讲解融了进来。
# 本文本身就是一个可以直接运行的 Jupyter Notebook，代码完整可用。英文原版代码见
# [harvardnlp/annotated-transformer][harvard-repo]，本中文版代码见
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
# # 在 Google Colab 中运行时取消下方注释（支持 PyTorch 2.x，无需已停更的 torchtext）：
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


# 设为 False 可跳过示例运行（比如只做语法检查或调试时）
warnings.filterwarnings("ignore")
RUN_EXAMPLES = True


# %%
# 后面反复用到的几个辅助函数和占位类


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
# > 正文部分译自 Vaswani 等人的原论文；带引用线（`>`）的段落是哈佛 NLP 团队的代码批注；
# > 带 **「深入解析」** 标题的段落整理自 pi-tau 的博客，用来把设计原因、公式推导和代码细节讲清楚。

# %% [markdown] id="7phVeWghTsp_"
# # 背景

# %% [markdown] id="83ZDS91dTsqA"
#
# Extended Neural GPU、ByteNet 和 ConvS2S 的设计初衷也是减少顺序计算。
# 它们都用卷积神经网络作基本模块，并行计算所有输入和输出位置的隐藏表示。
# 不过在这些模型里，要把任意两个位置的信号关联起来，所需的计算步数会随两个位置的距离拉远而增加——ConvS2S
# 是线性增长，ByteNet 是对数增长，距离越远就越难学到依赖关系。而在 Transformer
# 中，不管两个位置隔得多远，关联它们都只需要常数次运算；虽然对注意力加权后的位置求平均会损失一部分细节信息，
# 但我们可以用多头注意力（Multi-Head Attention）来弥补。
#
# 自注意力（Self-Attention，有时也叫内部注意力）通过关联同一个序列里的不同位置来计算整个序列的表示。
# 它在阅读理解、自动摘要、文本蕴含以及学习通用句子表示等任务上都已经取得了不错的效果。
# 端到端记忆网络（End-to-End Memory Networks）用的也是循环注意力机制，
# 而不是按序列顺序一步步展开的循环结构，在简单问答和语言建模任务上同样表现很好。
#
# 不过据我们所知，Transformer 是第一个完全只靠自注意力来计算输入和输出表示的序列转换模型，
# 里面既没有按序列对齐的 RNN，也没有用到卷积。

# %% [markdown]
# # 第一部分：模型架构

# %% [markdown] id="pFrPajezTsqB"
# # 模型架构

# %% [markdown] id="ReuU_h-fTsqB"
#
# 主流的神经序列转换模型大多采用编码器-解码器（Encoder-Decoder）结构
# [(文献)](https://arxiv.org/abs/1409.0473)。编码器先把输入序列
# $(x_1, \dots, x_n)$ 映射成一串连续的向量表示 $\mathbf{z} = (z_1, \dots, z_n)$；
# 解码器拿到 $\mathbf{z}$ 之后，再一个接一个地生成输出序列 $(y_1, \dots, y_m)$。
# 生成的每一步都是自回归（auto-regressive）的
# [(文献)](https://arxiv.org/abs/1308.0850)——也就是说，预测下一个输出时，
# 会把前面已经生成的结果也拼进输入里一起用。


# %% id="k0XGXhzRTsqB"
class EncoderDecoder(nn.Module):
    """
    标准的编码器-解码器结构，是本模型和许多序列模型的基础框架。
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        "接收带掩码的源序列 src 和目标序列 tgt，完成编码与解码。"
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        # src: (B, T_src) -> 词嵌入+位置编码 -> 编码器输出 memory: (B, T_src, d_model)
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        # tgt: (B, T_tgt) -> 结合编码器记忆 memory 解码 -> (B, T_tgt, d_model)
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


# %% id="NKGoH2RsTsqC"
class Generator(nn.Module):
    "定义标准的 linear + softmax 生成步骤。"

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        # 线性投影层，把隐藏维度 d_model 映射到词表大小 vocab
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # 沿最后一维取 log_softmax，数值更稳定，也方便后面直接算 KL 散度损失
        return log_softmax(self.proj(x), dim=-1)


# %% [markdown] id="mOoEnF_jTsqC"
#
# Transformer 也沿用了这个整体框架：编码器和解码器都由多层自注意力和逐位置全连接层堆叠而成，
# 分别对应下图（原论文图 1）的左右两部分。

# %% [markdown] id="oredWloYTsqC"
# ![](images/ModalNet-21.png)


# %% [markdown] id="bh092NZBTsqD"
# ## 编码器与解码器堆叠
#
# ### 编码器
#
# 编码器由 $N=6$ 个完全相同的层堆叠而成。


# %% id="2gxTApUYTsqD"
def clones(module, N):
    "复制出 N 个结构相同、参数各自独立的层。"
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# %% id="xqVTz9MkTsqD"
class Encoder(nn.Module):
    "核心编码器由 N 个编码器层堆叠而成。"

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        # 复制 N 个结构相同、参数独立的编码器层
        self.layers = clones(layer, N)
        # Pre-LN 结构下，整个编码器堆叠末尾需要再补一层 LayerNorm
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        "把输入序列和掩码逐层往下传，最后做一次 LayerNorm。"
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


# %% [markdown] id="GjAKgjGwTsqD"
#
# 编码器每层里的两个子层（自注意力层和前馈网络）外面都接了残差连接
# [(文献)](https://arxiv.org/abs/1512.03385)，后面再跟一层层归一化（LayerNorm）
# [(文献)](https://arxiv.org/abs/1607.06450)。


# %% id="3jKa_prZTsqE"
class LayerNorm(nn.Module):
    "层归一化（LayerNorm）模块（详见论文引用）。"

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        # 可学习的缩放参数 a_2 与平移参数 b_2，形状均为 (features,)
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        # 沿最后一个特征维度（d_model）求均值和标准差，做标准化后再缩放平移
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


# %% [markdown] id="nXSJ3QYmTsqE"
#
# 用公式写出来，每个子层的输出是 $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$，其中
# $\mathrm{Sublayer}(x)$ 是这个子层本身的计算函数。每个子层的输出在加回输入 $x$
# 并做归一化之前，都会先做一次 dropout
# [(文献)](http://jmlr.org/papers/v15/srivastava14a.html)。
#
# 为了方便接残差连接，模型里所有子层以及 embedding 层的输出维度都统一设成
# $d_{\text{model}}=512$。


# %% id="U1P7zI0eTsqE"
class SublayerConnection(nn.Module):
    """
    残差连接加上 LayerNorm。
    注意：为了代码简洁且训练更稳，这里把 LayerNorm 放在了子层前面（Pre-LN），而不是最后。
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "给任意输入输出同维度的子层套上 Pre-LN 和残差连接。"
        # x: (B, T, d_model) -> LayerNorm -> sublayer -> Dropout -> 加回原输入 x
        return x + self.dropout(sublayer(self.norm(x)))


# %% [markdown] id="ML6oDlEqTsqE"
#
# 编码器的每一层包含两个子层：第一层是多头自注意力（Multi-Head Self-Attention），
# 第二层是一个简单的逐位置全连接前馈网络。


# %% id="qYkUFr6GTsqE"
class EncoderLayer(nn.Module):
    "编码器的一层，由自注意力和前馈网络两个子层组成（具体实现见下文）。"

    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        "照着图 1 左侧的结构把两个子层串起来。"
        # 第 1 个子层：多头自注意力（Q、K、V 全是 x）
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 第 2 个子层：逐位置前馈网络
        return self.sublayer[1](x, self.feed_forward)


# %% [markdown] id="pitau_encoder_deep_dive"
# #### 深入解析：残差连接的两个作用，以及 Pre-LN 和 Post-LN 的区别
#
# 在 `EncoderLayer` 里，自注意力和前馈网络两个子层都带了残差连接，输入输出维度始终保持为
# $d_{\text{model}}$。残差连接在这里主要起两个作用：
#
# 1. **让深层网络更容易训练**：和 ResNet 一样，有了残差支路，梯度可以顺着加法直接往回传。
#    就算把层数堆深，多出来的层只要学出 $f(x) = 0$，就至少能保持浅层模型的效果，不会越堆越差。
# 2. **把位置信息一路传到顶层**：这一点对 Transformer 很重要。位置编码只在最底层的输入处加了一次；
#    如果没有残差连接，经过第一层自注意力的加权平均之后，原来的位置信号就会被冲淡很多，
#    后面的层很难单靠向量特征重新恢复出词的先后顺序。有了残差连接，底层的位置编码就能顺着主干一直保留到最后一层。
#
# 另外要注意代码和原论文公式的一个区别：原论文写的是
# $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$，把归一化放在残差相加之后，叫
# **Post-LN（后置层归一化）**；而上面 `SublayerConnection.forward` 实际写的是
# `x + self.dropout(sublayer(self.norm(x)))`，把 `LayerNorm` 挪到了子层最前面，叫
# **Pre-LN（前置层归一化）**。
#
# ![标准 Post-LN 编码器块（左）与前置层归一化 Pre-LN 编码器块（右）](images/pi-tau/encoder.png)
#
# 现在主流的实现基本都改用了 Pre-LN，原因很实在：第一，进自注意力层之前先做一次 `LayerNorm`，
# 能保证输入特征的均值约为 0、方差约为 1，后面算点积注意力时数值范围才可控；第二，实验表明
# [(Xiong et al., 2020)](https://arxiv.org/abs/2002.04745) Pre-LN
# 在训练初期梯度更稳，哪怕不做学习率预热（Warm-up）也能稳定收敛。
#
# 不过改成 Pre-LN 之后，每个编码器块只归一化自己的**输入**，主干上一路累加出来的最终输出还没有归一化。
# 所以上面的 `Encoder`（以及下面的 `Decoder`）在走完所有 $N$ 层之后，最后都得再补一次
# `self.norm(x)`。


# %% [markdown] id="7ecOQIhkTsqF"
# ### 解码器
#
# 解码器同样由 $N=6$ 个完全相同的层堆叠而成。


# %%
class Decoder(nn.Module):
    "通用的 N 层带掩码解码器。"

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        # 逐层传入目标序列 x、编码器记忆 memory 以及源端/目标端掩码
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


# %% [markdown] id="dXlCB12pTsqF"
#
# 除了编码器原有的两个子层外，解码器在中间多插了第三个子层，用来对编码器的输出做多头注意力
# （即交叉注意力层：`Q` 来自解码器上一层的输出，`K` 和 `V` 来自编码器最后一层的输出 `memory`）。
# 和编码器一样，每个子层外面也套了残差连接和层归一化。


# %% id="M2hA1xFQTsqF"
class DecoderLayer(nn.Module):
    "解码器的一层，由掩码自注意力、交叉注意力（src_attn）和前馈网络三个子层组成。"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        "照着图 1 右侧的结构依次把三个子层串起来。"
        m = memory
        # 第 1 个子层：带因果掩码的目标端自注意力，防止当前位置看到未来的词
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 第 2 个子层：交叉注意力（Q 来自解码器 x，K 和 V 来自编码器输出 m）
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        # 第 3 个子层：逐位置前馈网络
        return self.sublayer[2](x, self.feed_forward)


# %% [markdown] id="FZz5rLl4TsqF"
#
# 我们还修改了解码器里的自注意力子层，防止当前位置关注到后面的位置。有了这个掩码，
# 再加上解码器的输入整体往右错开了一位，预测位置 $i$ 的词时就只能依赖位置 $i$ 之前已经知道的输出。


# %% id="QN98O2l3TsqF"
def subsequent_mask(size):
    "屏蔽后续位置：生成下三角全为 True 的后续位置掩码（即因果掩码）。"
    attn_shape = (1, size, size)
    # triu(diagonal=1)：主对角线上方全为 1（未来位置），主对角线及下方全为 0
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(
        torch.uint8
    )
    # 取 == 0 后：下三角为 True（允许查看），上三角为 False（需要屏蔽）
    return subsequent_mask == 0


# %% [markdown] id="Vg_f_w-PTsqG"
#
# > 下面的注意力掩码图展示了目标序列里每个词（每一行）允许查看哪些位置（每一列）。
# > 训练时，当前词后面的未来词都会被屏蔽掉，阻止当前词关注后面的词。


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
# #### 深入解析：解码器的两类注意力，以及因果掩码与填充掩码
#
# 解码器块接收两个输入：目标序列 `x`（形状为 $B \times T_{\text{tgt}} \times d_{\text{model}}$）
# 和编码器输出的源序列表示 `memory`（形状为 $B \times T_{\text{src}} \times d_{\text{model}}$）。
# 它和编码器块主要有两点不同：
#
# 1. **带因果掩码的自注意力**：第一个子层在目标序列内部做自注意力，但会传入 `subsequent_mask`
#    生成的下三角布尔矩阵——即**后续位置掩码（Subsequent Mask，也叫因果掩码 Causal Mask）**，
#    把对角线右上方的未来位置全部挡住，保证生成过程严格按从左到右的顺序自回归。
# 2. **交叉注意力（Cross-Attention）**：第二个子层 `src_attn(x, m, m, src_mask)`
#    拿目标序列 `x` 算 **Query**，拿编码器输出 `m` 算 **Key** 和 **Value**。可以把 `m`
#    看成编码器整理好的源语言信息库，解码器每生成一个词就去库里查一遍，
#    所以单个注意力头在每条样本上算出的交叉注意力矩阵形状是 $T_{\text{tgt}} \times T_{\text{src}}$。
#
# ![前置层归一化（Pre-LN）Transformer 解码器块结构](images/pi-tau/decoder.png)
#
# 除了挡住未来词的**因果掩码**，按批次（batch）训练时还需要**填充掩码（Padding Mask）**。
# 同一个批次里的句子长短不一，短句子末尾会补上 `<blank>`（或 `<pad>`）凑齐长度。
# 这些补出来的填充位没有实际含义，算注意力时必须屏蔽掉，不能让正常词去关注它们。
#
# ![批次填充序列的掩码示意（True 表示该位置参与注意力运算）](images/pi-tau/mask.png)
#
# 从概念上讲，批次里每条句子的有效交互区域是一个 $T \times T$ 的方阵（如上图），合起来形状是
# $B \times T \times T$。不过在代码里（见第二部分的 `Batch` 类），源序列填充掩码只需要做成
# $B \times 1 \times T_{\text{src}}$，也就是在查询维度上用 `unsqueeze(-2)` 留个 `1`
# 靠广播对齐。这样写虽然没有屏蔽“填充位置作为 Query”的那几行，但结果完全一样——只要保证没有任何词去关注
# **作为 Key（列）的填充位**就够了；至于填充位自己输出什么，后面的损失函数本来就会直接忽略。
# 而在解码器自注意力里，`tgt_mask` 会把填充掩码和下三角因果掩码做逻辑与（`&`），一次把填充位和未来词全都屏蔽掉。


# %% [markdown] id="Qto_yg7BTsqG"
# ### 注意力机制
#
# 注意力函数做的事情，是把一个查询（Query）和一组键值对（Key-Value 对）映射成输出，其中
# Query、Key、Value 和最终输出都是向量。输出等于所有 Value 的加权和，而每个 Value
# 分到的权重，取决于 Query 和对应 Key 的匹配程度（相似度）。
#
# 我们把本文用的注意力叫做“缩放点积注意力”（Scaled Dot-Product Attention）。输入里的
# Query 和 Key 维度都是 $d_k$，Value 的维度是 $d_v$。计算时先拿 Query 和所有 Key 做点积，
# 把算出的结果除以 $\sqrt{d_k}$，再过一遍 softmax，就得到了每个 Value 对应的权重。
#
# ![](images/ModalNet-19.png)


# %% [markdown] id="EYJLWk6cTsqG"
#
# 实际写代码时，我们会把一组 Query 拼成矩阵 $Q$ 一起算，Key 和 Value 也分别拼成矩阵 $K$
# 和 $V$。输出矩阵的计算公式是：
#
# $$
#    \mathrm{Attention}(Q, K, V) =
#    \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
# $$


# %% id="qsoVxS5yTsqG"
def attention(query, key, value, mask=None, dropout=None):
    "计算缩放点积注意力（Scaled Dot-Product Attention）。"
    # 取最后一维大小，即单个注意力头的维度 d_k
    d_k = query.size(-1)
    # 算缩放点积得分：(..., T_q, d_k) x (..., d_k, T_k) -> (..., T_q, T_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # 把掩码为 0 的位置填成极小负数，过 softmax 后权重就会接近 0
        scores = scores.masked_fill(mask == 0, -1e9)
    # 沿最后一维（Key 维度）做 softmax 归一化，得到注意力权重矩阵
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    # 用注意力权重对 Value 加权求和，并一并返回权重矩阵供可视化使用
    return torch.matmul(p_attn, value), p_attn


# %% [markdown] id="jUkpwu8kTsqG"
#
# 最常见的两种注意力机制是加性注意力（Additive Attention）[(文献)](https://arxiv.org/abs/1409.0473)
# 和点积（乘性）注意力（Dot-Product Attention）。点积注意力和我们的算法基本一样，只是少了除以
# $\sqrt{d_k}$ 这一步；加性注意力则是用一个带单隐层的前馈网络来算 Query 和 Key 的匹配得分。
# 虽然两者的理论复杂度差不多，但点积注意力可以直接调用高度优化的矩阵乘法库，实际跑起来快得多，也更省显存。
#
# 当 $d_k$ 比较小时，两种注意力的效果差不多；但 $d_k$ 变大之后，不带缩放的点积注意力就不如加性注意力了
# [(文献)](https://arxiv.org/abs/1703.03906)。我们推测，当 $d_k$ 很大时，点积算出来的数值幅度会变得很大，
# 把 softmax 推入梯度极小的饱和区。（为什么点积会变大？假设向量 $q$ 和 $k$
# 的各个分量是相互独立的随机变量，均值为 $0$、方差为 $1$，那么它们的点积
# $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 均值还是 $0$，方差却变成了 $d_k$。）
# 为了抵消这种影响，我们给点积乘上 $\frac{1}{\sqrt{d_k}}$ 做缩放。


# %% [markdown] id="pitau_attention_deep_dive"
# #### 深入解析：为什么注意力要拆成 Q、K、V？——低秩分解与软键值查找
#
# 给定输入序列 $x_1, x_2, \dots, x_T$，我们想给每个位置 $x_i$ 算出一份融合了上下文的新表示
# $z_i$。RNN 靠按时间步串行递推来传上下文，没法并行；但如果直接对每个位置单独做线性变换
# $z_i = x_i W$，虽然能并行了，每个位置又只能看到自己，跟句子里的其他词完全断开。
#
# 自注意力的做法很直接：**先并行算出每个位置自己的特征，再按相关性加权合起来**。先给每个 $x_j$
# 算一个**值向量（Value）** $v_j = x_j V$，然后把输出 $z_i$ 写成所有位置值向量的加权和：
#
# $$ z_i = \sum_j \alpha_{ij} v_j $$
#
# 如果位置 $i$ 和位置 $j$ 关系密切，权重 $\alpha_{ij}$ 就应该大一些。怎么衡量两个向量的关系？
# 最现成的办法是直接做内积 $x_i x_j^T$。但内积是对称的（$x_i x_j^T = x_j x_i^T$），意味着
# “词 $i$ 对词 $j$ 的关注度”永远等于“词 $j$ 对词 $i$ 的关注度”，这在语言里显然不合理
# （比如代词需要重点关注它指代的名词，反过来却不一定）。
#
# 要打破对称性，可以在中间乘一个可学习的矩阵 $W$，把打分写成 $x_i W x_j^T$。再往前走一步，把
# $W$ 拆成两个小矩阵的乘积 $W = Q K^T$，打分公式就变成了：
#
# $$ \text{score}(i, j) = x_i Q K^T x_j^T = q_i k_j^T $$
#
# 这里的 $q_i = x_i Q$ 就是**查询向量（Query）**，$k_j = x_j K$ 就是**键向量（Key）**。
# 把打分过一遍 softmax 转成权重，再乘上 Value，就得到了整句话的注意力输出
# $z_i = \mathrm{softmax}(x_i Q K^T X^T) X V$。模型训练的过程，其实就是学着把需要配对的
# Query 和 Key 映射到向量空间里相近的位置。
#
# ![缩放点积注意力的矩阵运算过程](images/pi-tau/attention.png)
#
# 围绕这套公式，有四个在写代码时经常被问到的细节：
#
# 1. **既然 $Q$ 和 $K$ 总是连着乘在一起（$Q K^T$），为什么不直接学一个方阵 $W$，非要拆成两个矩阵？**
#    主要是为了**省参数和防过拟合（低秩分解）**。直接学一个方阵 $W$ 需要
#    $d_{\text{model}} \times d_{\text{model}}$ 个参数；拆成两个矩阵后，可以把 Query 和 Key
#    投影到小得多的子空间 $d_k \ll d_{\text{model}}$（比如从 512 维降到 64 维，每个矩阵只有
#    $d_{\text{model}} \times d_k$ 个参数），相当于强制 $W = Q K^T$ 的秩不超过 $d_k$。
#    判断两个词相不相关并不需要那么高的维度，压到低维既省算力，也不容易过拟合。
# 2. **为什么叫 Query、Key、Value？——把它看成数据库的“软查找”**
#    普通字典或键值数据库做的是“硬查找”（下图左）：拿 Query 去查表，精确命中某一个 Key，
#    原样返回它对应的 Value。注意力层做的则是**软查找**（下图右）：拿 Query 跟**所有** Key
#    算相似度，算出 $0$ 到 $1$ 之间的一组权重，再把所有 Value 按权重加权求和。
#    **自注意力**查的是当前这句话自己建的表；解码器的**交叉注意力**查的则是编码器用源语言句子建好的表。
#
# ![标准键值表硬检索（左）与注意力机制软检索（右）](images/pi-tau/key-value-store.png)
#
# 3. **前面算方差时假设 $q$ 和 $k$ 均值为 $0$、方差为 $1$，实际网络里真是这样吗？**
#    是的，这正好靠前面的 **LayerNorm** 和后面的 **Xavier 初始化** 配合保证：输入 $x$
#    进注意力层前刚做过 `LayerNorm`，均值已经是 $0$、方差已经是 $1$；而 $Q$、$K$
#    线性层用的是保持方差不变的 Xavier 初始化（权重标准差约为
#    $\sqrt{2 / (\text{fan\_in} + \text{fan\_out})}$），所以乘出来的 $q_i$ 和 $k_j$
#    方差确实接近 $1$，点积的标准差也就是 $\sqrt{d_k}$（比如 $d_k=64$ 时标准差是 $8$，
#    点积很容易冲到 $\pm 20$ 以上）。如果不除以 $\sqrt{d_k}$，过一遍 softmax
#    后概率几乎全集中到某一个词上，变成接近 one-hot 的分布，梯度就传不动了。
# 4. **隐藏的实现细节：为什么要对注意力权重 `p_attn` 直接做 dropout？**
#    看上面 `attention()` 里的 `p_attn = dropout(p_attn)`：刚做完 softmax，
#    紧接着就把一部分注意力权重随机置零（剩下的按 $1/(1-p)$ 放大），这会导致同一行的权重加起来不再等于
#    $1$。原论文没提这个细节，但官方代码以及后来的 BERT、GPT 全都这么写——随机屏蔽几个位置的注意力，
#    能防止模型过度依赖某一个词；等到了验证和推理阶段，dropout 自动关闭，权重之和就又回到严格的 $1$ 了。


# %% [markdown] id="bS1FszhVTsqG"
# ![](images/ModalNet-20.png)


# %% [markdown] id="TNtVyZ-pTsqH"
#
# 多头注意力让模型能同时从不同的表示子空间去关注不同位置的信息；如果只用一个注意力头，
# 一次加权平均就会把这些不同方面的信息混在一起。
#
# $$
# \mathrm{MultiHead}(Q, K, V) =
#     \mathrm{Concat}(\mathrm{head_1}, \dots, \mathrm{head_h})W^O \\
#     \text{其中}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
# $$
#
# 式中的投影矩阵都是可学习的参数：$W^Q_i \in \mathbb{R}^{d_{\text{model}} \times d_k}$、
# $W^K_i \in \mathbb{R}^{d_{\text{model}} \times d_k}$、
# $W^V_i \in \mathbb{R}^{d_{\text{model}} \times d_v}$ 以及
# $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$。
#
# 本文使用 $h=8$ 个并行的注意力头，每个头的维度设为
# $d_k = d_v = d_{\text{model}}/h = 64$。因为每个头的维度缩小到了原来的 $1/8$，
# 8 个头加起来的总计算量和做一次全维度的单头注意力差不多。


# %% id="D2LBMKCQTsqH"
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        "传入注意力头数 h 和模型维度 d_model。"
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # 这里默认 d_v 和 d_k 相等（例如 512 // 8 = 64）
        self.d_k = d_model // h
        self.h = h
        # 准备 4 个 (d_model, d_model) 线性层：前 3 个分别映射 Q、K、V，第 4 个是输出矩阵 W^O
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        "按图 2 实现多头注意力。"
        # query: (B, T_q, d_model), key/value: (B, T_k, d_model)
        if mask is not None:
            # 在头维度（dim=1）扩一维，让同一个掩码广播到所有 h 个头上
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) 一次性完成线性投影并拆成多头：(B, T, d_model) -> (B, T, h, d_k) -> (B, h, T, d_k)
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) 并行算完所有头的注意力：x 为 (B, h, T_q, d_k)，attn 为 (B, h, T_q, T_k)
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) 把多头拼回原维度：(B, h, T_q, d_k) -> (B, T_q, h, d_k) -> (B, T_q, d_model)
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        # 最后过第 4 个线性层 W^O：(B, T_q, d_model) -> (B, T_q, d_model)
        return self.linears[-1](x)


# %% [markdown] id="pitau_mha_deep_dive"
# #### 深入解析：多头拆分的作用与单矩阵打包计算
#
# 就算除以了 $\sqrt{d_k}$，单次 softmax 算出来的权重往往还是由某一个最相关的词占大头。
# 如果想让当前词同时关注好几个不同角度的信息（比如一个头找句子的主语，另一个头找修饰词），
# 就需要准备 $h$ 组独立的 $(Q, K, V)$ 投影矩阵——每组叫一个“注意力头”，算完把所有头的输出拼起来，
# 再用矩阵 $W^O$ 线性变换回 $d_{\text{model}}$ 维。注意 Query 和 Key 要做点积，维度必须一样；
# Value 的维度理论上可以不同，但代码里一般直接取 $d_k = d_v = d_{\text{model}} / h$，
# 这样增加头数也不会增加总参数量。
#
# 写代码时有个很实用的加速技巧：`MultiHeadedAttention` 并没有真的建 $3h$ 个
# $d_{\text{model}} \times d_k$ 的小线性层再去循环调用，而是直接建了三个
# $d_{\text{model}} \times d_{\text{model}}$ 的大线性层（`self.linears` 的前三个）。
# 前向计算时，一次矩阵乘法就能把所有头的投影全算出来，再用
# `.view(nbatches, -1, self.h, self.d_k).transpose(1, 2)` 把张量重排成
# `(B, h, T, d_k)`，交给 GPU 一次性并行算完所有 $h$ 个头的注意力。最后拼接各头时反过来做：先
# `transpose(1, 2)` 把头维度换回后面，调 `.contiguous()` 把内存排连续，再
# `.view(nbatches, -1, self.h * self.d_k)` 合回 512 维，送进第四个线性层 $W^O$。


# %% [markdown] id="EDRba3J3TsqH"
# ### 注意力机制在模型中的应用
#
# Transformer 在三个地方用到了多头注意力：
#
# 1) **编码器-解码器注意力层（交叉注意力）**：Query 来自解码器上一层的输出，Key 和 Value
# 来自编码器的最终输出。这样解码器的每个位置都能看到输入序列的全部位置，作用和传统 seq2seq
# 模型里的注意力机制一样 [(文献)](https://arxiv.org/abs/1609.08144)。
#
# 2) **编码器自注意力层**：Query、Key、Value 全都来自编码器上一层的输出，
# 因此编码器里的每个位置都能关注上一层的所有位置。
#
# 3) **解码器自注意力层**：解码器里的每个位置只能关注它前面以及它自身的位置。为了保证自回归属性，
# 不能让后面的未来信息往左漏过来；具体做法是在缩放点积注意力内部，把 softmax
# 输入里所有不该看到的位置都填成 $-\infty$（代码里填的是 `-1e9`）。

# %% [markdown] id="M-en97_GTsqH"
# ## 逐位置前馈网络
#
# 除了注意力子层，编码器和解码器的每一层还带有一个全连接前馈网络（FFN），
# 对序列中的每个位置分别做相同的变换（位置之间互不影响）。它由两个线性层和中间的一个 ReLU 激活函数组成：
#
# $$\mathrm{FFN}(x)=\max(0, xW_1 + b_1) W_2 + b_2$$
#
# 同一层里，所有位置共用同一套线性层参数；但不同层之间的参数是各自独立的。换个角度看，
# 这相当于连续做两次卷积核大小为 1 的一维卷积。输入和输出的维度都是 $d_{\text{model}}=512$，
# 中间隐层的维度放大到 $d_{ff}=2048$（即第一层把 512 维升到 2048 维，过 ReLU 后第二层再压回 512 维）。


# %% id="6HHCemCxTsqH"
class PositionwiseFeedForward(nn.Module):
    "实现逐位置前馈网络（FFN）。"

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        # 第一层把维度从 d_model 升到 d_ff（默认 512 -> 2048）
        self.w_1 = nn.Linear(d_model, d_ff)
        # 第二层再把维度从 d_ff 压回 d_model（默认 2048 -> 512）
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # (B, T, d_model) -> w_1 -> ReLU -> Dropout -> w_2 -> (B, T, d_model)
        return self.w_2(self.dropout(self.w_1(x).relu()))


# %% [markdown] id="pitau_ffn_deep_dive"
# #### 深入解析：为什么注意力层后面还要接一个前馈网络？
#
# 自注意力层里虽然有个非线性的 softmax，但**对 Value 向量本身其实只做了线性加权求和**：
# 一旦权重 $\alpha_{ij}$ 算好，输出 $z_i = \sum_j \alpha_{ij} (x_j W^V) W^O$
# 就是输入向量的纯线性组合。如果中间不插非线性激活层，光把好几层自注意力直接叠在一起，
# 本质上只是在反复对值向量做线性重平均，很难抽出复杂的非线性特征。
#
# 所以每个自注意力层后面都接了一个两层 MLP，对每个位置的向量单独做一次非线性变换。
# 中间隐层一般设成输入维度的 $2\sim 8$ 倍（这里是 $4 \times 512 = 2048$）：
# 这种“宽而浅”的网络在 GPU 上比“窄而深”的网络更容易并行跑满算力。
#
# 那能不能把这里的逐位置 MLP（核大小为 1 的卷积）换成核更大的卷积层？这要看任务特点。比如语音合成模型
# [FastSpeech (Ren et al., 2019)](https://arxiv.org/abs/1905.09263)
# 就把这两个线性层换成了核大小大于 1 的一维卷积，因为在语音的音素或帧序列里，
# 相邻位置之间的局部连续性比文本里的词要强得多。

# %% [markdown] id="dR1YM520TsqH"
# ## 词嵌入与 Softmax
#
# 和其他序列转换模型一样，我们用可学习的 embedding 层把输入 token 和输出 token 转成
# $d_{\text{model}}$ 维的向量；解码器输出后，也照常用一个线性层加 softmax 来算出预测下一个
# token 的概率。在本模型中，源语言与目标语言两个 embedding 层，以及 softmax 前面的线性输出层，
# 这三处共用同一个权重矩阵 [(文献)](https://arxiv.org/abs/1608.05859)。另外在 embedding
# 层里，我们会把查表得到的权重乘上 $\sqrt{d_{\text{model}}}$。


# %% id="pyrChq9qTsqH"
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        # 词嵌入查表矩阵，形状为 (vocab, d_model)
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        # 查表后乘上 sqrt(d_model)，把词向量幅度放大到与位置编码同一量级
        return self.lut(x) * math.sqrt(self.d_model)


# %% [markdown] id="pitau_embeddings_deep_dive"
# #### 深入解析：三处权重共享的适用条件与 $\sqrt{d_{\text{model}}}$ 缩放的来由
#
# 编码器和解码器主干接收的都是连续向量序列——如果输入本身已经是向量（比如音频特征或图像块），直接送进去就行；
# 处理文本时，才需要先用 embedding 层把离散的 token（词元）ID 查表转成向量。原论文第 3.4
# 节提到了两处权重共享，写代码时需要搞清楚它们的前提和影响：
#
# 1. **源语言和目标语言共用同一个 embedding 矩阵，做机器翻译时行得通吗？**
#    做文本摘要或单语问答时，输入输出本来就是同一种语言，共用词表和 embedding 矩阵很自然。
#    但翻译涉及两种语言，词表怎么共用？前提是用 **BPE（字节对编码）子词词表**。
#    [(Press & Wolf, 2016)](https://arxiv.org/abs/1608.05859)
#    统计发现，像英德、英法这类同语系语言，切成子词之后有 **85%～90%** 的子词都是两边共用的，所以合用一张大词表很划算。
#    但如果两种语言文字完全不同（比如中英翻译），或者像本文第三部分那样各自按词分词，
#    源端和目标端还是应该各建各的 embedding 层。
# 2. **目标端 embedding 与末尾输出层共享权重，为什么要乘 $\sqrt{d_{\text{model}}}$？**
#    把目标端 embedding 矩阵直接复用到解码器最后的线性投影层（PyTorch 里
#    `nn.Embedding(vocab, d_model)` 和 `nn.Linear(d_model, vocab)` 的 `.weight`
#    形状都是 `(vocab, d_model)`，连转置都不用做），能省掉一大块词表参数。
#    但同一个矩阵同时承担这两项作用时，**两边对初始化方差的要求是矛盾的**：
#    - **当末尾线性层用时**：输出就是未归一化的预测得分 logits，马上要进 softmax。为了防止初始
#      logits 数值太大把 softmax 推入饱和区，权重得按 Xavier 这类方法缩小初始化，标准差大约是
#      $1 / \sqrt{d_{\text{model}}}$。
#    - **当 embedding 查表用时**：查表只是按索引取出一行，不做矩阵乘加求和。如果权重标准差只有
#      $1 / \sqrt{d_{\text{model}}}$（注意下文 `make_model` 会对所有二维以上参数统一跑一遍
#      `xavier_uniform_`，embedding 矩阵也会被设成这个量级），查出来的词向量方差就只有
#      $1 / d_{\text{model}}$（$d_{\text{model}}=512$ 时标准差不到 $0.05$）。
#      而后面马上要相加的位置编码幅值是 $\pm 1$ 左右，直接加在一起，词向量本身的信号就会被位置编码淹没。
#
#    所以在 `Embeddings.forward` 里给查表结果乘上 $\sqrt{d_{\text{model}}}$，
#    就是为了把词向量的数值尺度拉回到 $1$ 左右，既不影响末尾线性层保持小方差，又能跟位置编码按同一量级相加。

# %% [markdown] id="vOkdui-cTsqH"
# ## 位置编码
#
# 因为模型里既没有循环结构也没有卷积，要想让模型知道序列里词的先后顺序，就必须把 token
# 的相对或绝对位置信息加进去。为此，我们在编码器和解码器最底部的输入 embedding 上加上了
# “位置编码”（Positional Encoding）。位置编码的维度也是 $d_{\text{model}}$，
# 所以可以直接和词向量相加。位置编码有很多种设计，可以用固定的公式算，也可以当成参数去学
# [(文献)](https://arxiv.org/pdf/1705.03122.pdf)。
#
# 本文用不同频率的正弦和余弦函数来生成位置编码：
#
# $$PE_{(pos,2i)} = \sin\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
#
# $$PE_{(pos,2i+1)} = \cos\left(pos / 10000^{2i/d_{\text{model}}}\right)$$
#
# 其中 $pos$ 是词在序列里的位置，$i$ 是维度下标。也就是说，位置编码的每一个维度都对应一条正弦波，
# 波长从 $2\pi$ 到 $10000 \cdot 2\pi$ 按等比数列拉长。选这组函数，
# 是因为我们认为它方便模型学习按相对位置去分配注意力：对于任意固定的位置间隔 $k$，$PE_{pos+k}$
# 都可以写成 $PE_{pos}$ 的线性变换。
#
# 另外，在编码器和解码器里，把 embedding 和位置编码相加之后还会再做一次 dropout。
# 基础模型（base model）使用的丢弃率是 $P_{\text{drop}}=0.1$。


# %% id="zaHGD4yJTsqH"
class PositionalEncoding(nn.Module):
    "实现正余弦位置编码。"

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 在对数空间里一次性算好位置编码矩阵 pe: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # position: (max_len, 1)，对应公式里的 pos
        position = torch.arange(0, max_len).unsqueeze(1)
        # div_term: (d_model // 2,)，对应公式里的 1 / 10000^(2i / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        # 偶数下标维度用 sin，奇数下标维度用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 扩出 batch 维度：(1, max_len, d_model)，方便和 (B, T, d_model) 广播相加
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # 按当前序列长度 T 取出前 T 个位置的编码（固定编码，不需要梯度），叠加到词向量上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


# %% [markdown] id="EfHacTJLTsqH"
#
# > 下图画出了位置编码里的几条正弦波：随着序列位置往后走，每个维度的波形都有各自不同的频率和相位偏移。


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
# 我们也试过改用可学习的位置编码 [(文献)](https://arxiv.org/pdf/1705.03122.pdf)，
# 结果两种做法的效果几乎没有差别。最后选定正余弦方案，是因为它更有可能外推到比训练样本更长的序列上。


# %% [markdown] id="pitau_pos_embed_deep_dive"
# #### 深入解析：自注意力的顺序无关性、`register_buffer` 与可学习位置编码
#
# 单看自注意力层和逐位置前馈网络，它们对输入顺序是完全不敏感的（数学上叫**置换等变性**）：
# 如果不加位置编码，把输入句子里的词顺序打乱，输出的向量序列也只是跟着按同样的顺序换个位置，
# 每个词算出来的向量值一点都不会变——整个网络退化成了“词袋”模型，分不清“狗咬人”还是“人咬狗”。
#
# ![由缩放后的词嵌入与位置编码相加并经 Dropout 输出的完整嵌入模块](images/pi-tau/embedding.png)
#
# 看上面这张完整输入模块的流程图，写代码时有三个实用细节：
#
# 1. **相加还是拼接？固定正余弦还是直接学？**
#    把词向量和位置编码直接相加（而不是拼成 $2 d_{\text{model}}$ 维），后面所有层的矩阵维度都不用变大。
#    至于选固定正余弦还是随机初始化一张可学习的位置表 `nn.Parameter(torch.randn(max_len, d_model))`，
#    后来的 BERT、GPT 等模型很多都直接用了写起来更省事的可学习位置编码（源端和目标端还可以共用同一张位置表）。
# 2. **为什么要用 `self.register_buffer("pe", pe)`？**
#    如果直接写 `self.pe = pe` 存成普通属性，调 `model.to("cuda")` 把模型移到 GPU 时，`pe`
#    还会留在 CPU 上，前向计算一相加就会报设备不一致的错；反过来如果包成 `nn.Parameter`，
#    优化器又会把它当成可训练权重去更新。用 `register_buffer` 注册成模块缓冲区后，它既不参与梯度更新，
#    又能跟着模型自动切换到同一个 GPU/CPU 设备，保存 `state_dict` 时也会一起存下来，
#    前向计算时直接切片 `self.pe[:, :x.size(1)]` 就能用。
# 3. **注意最大长度 `max_len` 上限**：不管是用预计算好的 `pe` 缓冲区还是可学习的位置表，
#    能处理的序列长度都不能超过初始化时设的 `max_len`（上面默认是 `5000`）。如果是自己写的查表式位置编码，
#    序列超长时在 GPU 上越界索引报出的 CUDA 错误往往很难排查，工程代码里最好在 `forward`
#    开头显式检查一下序列长度有没有超过 `max_len`。

# %% [markdown] id="iwNKCzlyTsqI"
# ## 完整模型
#
# > 下面定义一个组装函数，传入超参数就能搭出完整的 Transformer 模型。


# %% id="mPe1ES0UTsqI"
def make_model(
    src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1
):
    "辅助函数：根据超参数搭建完整的编码器-解码器 Transformer 模型。"
    # 用 deepcopy 给编码器、解码器各子模块创建独立的权重副本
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

    # 原版代码里一个很重要的细节：
    # 用 Glorot / fan_avg（即 Xavier 均匀分布）初始化所有二维以上的权重矩阵。
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# %% [markdown] id="pitau_full_model_deep_dive"
# #### 深入解析：整体数据流、跨层连接方式与训练时的 Teacher Forcing
#
# 下图把 Pre-LN Transformer 从输入 token 到输出词表得分的完整计算流程串了起来：
#
# ![Pre-LN Transformer 完整模型架构与数据流图](images/pi-tau/transformer.png)
#
# 结合整张图和代码，重点看两件事：
#
# 1. **训练前向计算里的 Teacher Forcing（教师强制）**：训练时调
#    `model.forward(src, tgt, src_mask, tgt_mask)`，传入的源序列形状是
#    $B \times T_{\text{src}}$，目标序列是 $B \times T_{\text{tgt}}$，最后经 `Generator`
#    算出形状为 $B \times T_{\text{tgt}} \times V_{\text{tgt}}$ 的词表对数概率。注意训练时用的是
#    **Teacher Forcing**：不管模型在位置 $i$ 猜出了什么词，预测位置 $i+1$ 时喂给解码器的永远是
#    **标准答案（Ground-Truth）**里的真实前缀词。因为标准答案整句都是现成的，再配上挡住未来词的下三角因果掩码，
#    解码器就能在一次前向传播里把整句话所有位置的预测同时并行算完。
# 2. **为什么解码器的每一层都只查编码器的“最后一层”输出？**
#    看图中间的横线：源序列跑完编码器的全部 $N$ 层（以及顶部的 `LayerNorm`）后，得到的同一份最终输出
#    `memory` 会原样传给解码器的**每一层**。也就是说，哪怕是解码器的第一层，
#    查到的也已经是源序列最顶层、最抽象的表示。其实你也可以设想一种像 **U-Net** 那样的对称接法——让第
#    $l$ 层解码器去查第 $l$ 层编码器的输出，让浅层解码器先看偏词法和局部句法的浅层特征；
#    甚至把编码器所有层的输出拼起来降维后一起传给解码器。不过那需要编码器和解码器层数严格相等，
#    实际应用里大家基本还是沿用“只传编码器最后一层输出”的标准接法，简单且效果足够好。

# %% [markdown]
# ## 推理测试
#
# > 下面我们跑一次前向推理，看看模型怎么生成预测结果。这里试着让模型原样背出输入的数字序列；
# > 你会看到输出完全是乱猜的，因为模型还没训练过。下一节我们会写好训练函数，
# > 真正把这个模型训到能背出 `1` 到 `10`。


# %%
def inference_test():
    # 建一个词表大小为 11、堆叠 2 层的小模型做推理测试
    test_model = make_model(11, 11, 2)
    test_model.eval()
    # 输入序列形状 (1, 10)，掩码全 1 表示没有填充位置
    src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    src_mask = torch.ones(1, 1, 10)

    # 源序列只需编码一次，得到 memory: (1, 10, d_model)
    memory = test_model.encode(src, src_mask)
    # 用起始符 0 初始化已生成序列 ys，形状 (1, 1)
    ys = torch.zeros(1, 1).type_as(src)

    for i in range(9):
        out = test_model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        # 取最后一个位置的解码输出，算出词表上的对数概率分布并选出概率最大的词
        prob = test_model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        # 把新预测的词拼到 ys 末尾，供下一步解码使用
        ys = torch.cat(
            [ys, torch.empty(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )

    print("未训练模型的预测输出示例:", ys)


def run_tests():
    for _ in range(10):
        inference_test()


show_example(run_tests)


# %% [markdown] id="pitau_inference_deep_dive"
# #### 深入解析：自回归贪心解码与批量推理时的结束判断
#
# 拿上面的 `inference_test()` 跟训练时的 `forward()` 一比，就能看清**训练能并行、推理得串行**的区别。
# 推理时手里没有标准答案可以喂，只能用**贪心解码（Greedy Decoding）**（或者后面讲的束搜索），一个
# token 接一个 token 地往后生成：
#
# 1. **源序列只编码一次**：进循环前先跑一次 `memory = test_model.encode(src, src_mask)`。
#    生成过程中源句子不会变，算好的 `memory` 在后面每一步解码时直接拿来复用就行，不用反复跑编码器。
# 2. **传入起始符，每次只取最后一步的预测**：先用起始符（`<bos>` 或 `<s>`，上面例子里用数字 `0`
#    代替）初始化已生成序列 `ys`。每一步循环把目前已经生成的整段 `ys` 送进解码器；虽然解码器会算出 `ys`
#    每个位置上的词表得分，但我们只关心**最后一个位置** `out[:, -1]`，用 `torch.max`
#    挑出概率最大的词拼到 `ys` 末尾，再进下一步循环。（顺便一提，开头传入的不一定非得是专门的
#    `<bos>`，你也可以传入几个词表里的普通词当开头，让模型接着往下续写。）
# 3. **真实任务里怎么判断一批句子全部生成完了？** 上面的测试已知目标长度就是 10 个数，所以直接固定循环了
#    9 次。但在机器翻译这类变长生成任务里，模型得一直生成到输出结束符（`<eos>` 或 `</s>`），
#    或者达到最大长度 `max_len` 才停。如果一次同时解码一个批次（$B$ 条句子），不同句子输出 `<eos>`
#    的早晚通常不一样：代码里一般会维护一个字典或布尔数组 `done = {i: False for i in range(B)}`
#    记录每条句子有没有生成过 `<eos>`，哪条遇到了就标为 `True`，等整个批次全部变成 `True`
#    再跳出循环，最后把每条句子第一个 `<eos>` 后面多余的 token 截掉即可。另外别忘了推理时要切到
#    `model.eval()` 并加上 `torch.no_grad()`。


# %% [markdown]
# # 第二部分：模型训练

# %% [markdown] id="05s6oT9fTsqI"
# # 训练
#
# 本节介绍模型的训练方案。

# %% [markdown] id="fTxlofs4TsqI"
#
# > 先插一段简短的工具代码：在进入论文的训练细节之前，我们先准备几个训练标准编码器-解码器模型要用的组件。首先定义一个
# > `Batch` 对象，用来存放训练用的源句子和目标句子，并构造对应的注意力掩码（mask）。

# %% [markdown] id="G7SkCenXTsqI"
# ## 批处理与掩码


# %%
class Batch:
    """训练时存放一个批次的数据及对应掩码的对象。"""

    def __init__(self, src, tgt=None, pad=2):  # 2 = <blank> 填充符下标
        self.src = src
        # src: (batch, src_len) -> src_mask: (batch, 1, src_len)，遮住填充位
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            # 解码器输入去掉最后一个 token: (batch, tgt_len - 1)
            self.tgt = tgt[:, :-1]
            # 训练标签去掉第一个起始符 token: (batch, tgt_len - 1)
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            # 统计非填充的有效目标 token 总数，用来对损失做归一化
            self.ntokens = (self.tgt_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        "构造掩码，同时屏蔽填充位（padding）和当前位置之后的词。"
        # 填充掩码: (batch, 1, L)，其中 L = tgt_len - 1
        tgt_mask = (tgt != pad).unsqueeze(-2)
        # 与下三角因果掩码 (1, L, L) 取按位与，广播成 (batch, L, L)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(
            tgt_mask.data
        )
        return tgt_mask


# %% [markdown]
# #### 深入解析：为什么解码器输入与训练标签要错开一位？
#
# 训练采用 Teacher Forcing（每次直接把真实的上一词喂给解码器）。假设一条目标句子首尾加上起止符后是
# `[<s>, y_1, y_2, ..., y_m, </s>]`，看 `Batch.__init__` 里的这两行切片：
#
# - 喂给解码器的输入是 `self.tgt = tgt[:, :-1]`（去掉最后一个 token）；
# - 算损失用的目标标签是 `self.tgt_y = tgt[:, 1:]`（去掉第一个 token）。
#
# 为什么要错开一位？因为解码器在位置 $0$ 读入起始符 `<s>`，要预测的是第一个词 $y_1$；读到最后一个词
# $y_m$ 时，要预测的是结束符 `</s>`。我们不需要把 `</s>` 再作为输入喂给解码器——遇到 `</s>`
# 句子就已经结束了，模型只需要学会在句末**预测出** `</s>` 就行。
#
# 除此之外，`Batch` 还顺手做好了三件事：
#
# 1. **源句子填充掩码 `src_mask`**：用 `(src != pad).unsqueeze(-2)` 标出非填充位置（形状为
#    `(batch, 1, src_len)`），不让编码器自注意力和解码器交叉注意力去关注 `<blank>` 填充位。
# 2. **目标句子掩码 `tgt_mask`**：`make_std_mask` 把填充掩码 `(tgt != pad).unsqueeze(-2)`
#    和下三角掩码 `subsequent_mask` 取按位与（`&`），同时屏蔽 `<blank>` 填充位和当前位置之后的词。
# 3. **有效 token 数 `ntokens`**：统计 `tgt_y` 里非填充 token 的总数，后面算平均损失时按实际有效
#    token 数归一化，不让填充位稀释损失。

# %% [markdown] id="cKkw5GjLTsqI"
#
# > 接下来写一个通用的训练和评估循环函数 `run_epoch` 来记录损失。它接收一个损失计算函数
# > `loss_compute`，在训练模式下反传梯度，并调用优化器和学习率调度器更新参数。

# %% [markdown] id="Q8zzeUc0TsqJ"
# ## 训练循环


# %%
class TrainState:
    """记录训练步数、梯度累积步数、样本数和已处理的 token 总数。"""

    step: int = 0  # 当前轮次内的步数
    accum_step: int = 0  # 参数实际更新的步数（梯度累积步数）
    samples: int = 0  # 已训练的样本总数
    tokens: int = 0  # 已处理的 token 总数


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
    """跑完一个完整的训练轮次（epoch）或验证轮次。"""
    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    n_accum = 0
    for i, batch in enumerate(data_iter):
        # 前向传播，输出 out 形状为 (batch, tgt_len - 1, d_model)
        out = model.forward(
            batch.src, batch.tgt, batch.src_mask, batch.tgt_mask
        )
        # loss 用于统计打印，loss_node 保留计算图用于反向传播
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.ntokens)
        # loss_node = loss_node / accum_iter
        if mode == "train" or mode == "train+log":
            loss_node.backward()
            train_state.step += 1
            train_state.samples += batch.src.shape[0]
            train_state.tokens += batch.ntokens
            # 每累积 accum_iter 个小批次更新一次参数
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                n_accum += 1
                train_state.accum_step += 1
            # 每一步都按学习率公式更新学习率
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
# 实际训练 Transformer 时，反向传播阶段经常用到两个工程技巧：
#
# 1. **梯度累积（`accum_iter`）**：原论文一个批次大约塞进 25,000 个源语言 token 和 25,000
#    个目标语言 token，单张显卡的显存通常装不下这么大的批次。`run_epoch` 里每跑 `accum_iter`
#    个小批次才调一次 `optimizer.step()` 更新参数并清空梯度（`zero_grad`），相当于把多个小批次的梯度累加起来，
#    用小显存模拟大批次训练（更严谨的做法还可以取消上面那行
#    `loss_node = loss_node / accum_iter` 的注释，把反传梯度按累积步数取平均）。
# 2. **梯度裁剪（Gradient Clipping）**：深层注意力网络在训练刚开始、或者碰到特别长的句子时，
#    梯度偶尔会突然爆大。实际写训练代码时（比如
#    pi-tau 的实现），一般会在 `loss.backward()` 之后、`optimizer.step()` 之前加一行
#    `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`，把所有参数梯度的总
#    $L_2$ 范数上限卡在 `1.0`，防止单步梯度过大把参数更新坏。

# %% [markdown] id="aB1IF0foTsqJ"
# ## 训练数据与批处理
#
# 我们在标准的 WMT 2014 英语-德语数据集上训练模型，其中包含约 450 万个句子对。句子用字节对编码（BPE）分词，源语言和目标语言共用一个约
# 37,000 个 token 的词表。对于英语-法语翻译，我们使用规模大得多的 WMT 2014 英语-法语数据集，共
# 3,600 万个句子，并拆分成 32,000 个 word-piece 的词表。
#
# 我们把长度相近的句子对凑到同一个批次里。每个训练批次的句子对大约包含 25,000 个源语言 token 和
# 25,000 个目标语言 token。

# %% [markdown] id="F1mTQatiTsqJ" jp-MarkdownHeadingCollapsed=true tags=[]
# ## 硬件与训练耗时
#
# 我们在一台配有 8 张 NVIDIA P100 GPU 的机器上训练模型。使用论文中超参数的基础模型（base
# model）每跑一步大约需要 0.4 秒，一共训练 10 万步（12 小时）。大模型（big model）每步需要 1.0
# 秒，一共训练 30 万步（3.5 天）。

# %% [markdown] id="-utZeuGcTsqJ"
# ## 优化器
#
# 我们使用 Adam 优化器 [(文献)](https://arxiv.org/abs/1412.6980)，参数设为
# $\beta_1=0.9$、$\beta_2=0.98$、$\epsilon=10^{-9}$。训练过程中按下面的公式动态调整学习率：
#
# $$
# \text{lrate} = d_{\text{model}}^{-0.5} \cdot
#   \min(\text{step\_num}^{-0.5},
#     \text{step\_num} \cdot \text{warmup\_steps}^{-1.5})
# $$
#
# 也就是说，前 $\text{warmup\_steps}$ 步先线性调高学习率（预热），之后再按步数平方根的倒数逐步衰减。这里取
# $\text{warmup\_steps}=4000$。

# %% [markdown] id="39FbYnt-TsqJ"
#
# > 注意：这一步非常关键，训练这个模型时一定要用这套学习率设置。

# %% [markdown] id="hlbojFkjTsqJ"
#
# > 下面画出几组不同模型维度（$d_{\text{model}}$）和预热步数下的学习率变化曲线。


# %% id="zUz3PdAnVg4o"
def rate(step, model_size, factor, warmup):
    """
    LambdaLR 从第 0 步开始算；把 step=0 设为 1，避免出现 0 的负数次幂。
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

    # 依次跑完 opts 里的 3 组超参数配置
    for idx, example in enumerate(opts):
        # 每组配置模拟运行 20000 步
        optimizer = torch.optim.Adam(
            dummy_model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9
        )
        lr_scheduler = LambdaLR(
            optimizer=optimizer, lr_lambda=lambda step: rate(step, *example)
        )
        tmp = []
        # 模拟 2 万步训练，记下每一步的学习率
        for step in range(20000):
            tmp.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            lr_scheduler.step()
        learning_rates.append(tmp)

    learning_rates = torch.tensor(learning_rates)

    # 取消 Altair 默认的 5000 行数据上限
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
# #### 深入解析：为什么原版离不开学习率预热，而 Pre-LN 可以直接用 AdamW？
#
# 为什么上面的批注专门提醒“一定要用这套学习率设置”？根源在于原论文用的是**后置层归一化（Post-LN）**：
#
# - 原论文把 LayerNorm 放在残差相加之后。后续研究（[Xiong et al.,
#   2020](https://arxiv.org/abs/2002.04745)）指出，Post-LN
#   在刚初始化时，越靠近输出层的参数梯度越大，而且不会随层数加深而变小；如果一上来就给大步长，前几百步很容易直接训崩。所以
#   Post-LN 必须靠上面这套 **Noam 预热学习率**从小步长慢慢升上去，同时把 Adam 的 $\beta_2$ 设成
#   $0.98$（比默认的 $0.999$ 更快跟上早期梯度的剧烈变化）。
# - 反过来，像本文第一部分代码和 pi-tau 那样改用**前置层归一化（Pre-LN）**（把 LayerNorm
#   挪到每个子层的输入端，并在编码器、解码器末尾各补一个 `LayerNorm`），残差主干一路直通，初始梯度大小就稳定得多。在序列反转或
#   Multi30k 这类中小型任务上，哪怕**不做学习率预热**，直接用 **AdamW**（比如 `lr=1e-3` 或
#   `1e-4`、`weight_decay=1e-4`）加上梯度裁剪 `clip_grad_norm_`，从第 1
#   步就能平稳收敛。到了现在的大模型预训练，最常见的组合则是“Pre-LN + AdamW + 短预热 + 余弦退火衰减”。

# %% [markdown] id="7T1uD15VTsqK"
# ## 正则化
#
# ### 标签平滑
#
# 训练时我们使用标签平滑（Label Smoothing），参数取 $\epsilon_{ls}=0.1$
# [(文献)](https://arxiv.org/abs/1512.00567)。这会让困惑度（perplexity）变差一些，
# 因为模型学会了不把预测说得太绝对；但能实实在在提高准确率和
# BLEU 分数。

# %% [markdown] id="kNoAVD8bTsqK"
#
# > 这里用 KL 散度损失（`nn.KLDivLoss`）来实现标签平滑。我们不用非 0 即 1 的 one-hot
# > 目标分布，而是构造一个平滑分布：把正确词的目标概率设为 `confidence`（即 $1 - \epsilon_{ls}$），再把剩下的
# > `smoothing`（即 $\epsilon_{ls}$）平分给词表里的其他有效词。


# %% id="shU2GyiETsqK"
class LabelSmoothing(nn.Module):
    "实现标签平滑。"

    def __init__(self, size, padding_idx, smoothing=0.0):
        super(LabelSmoothing, self).__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx  # <blank> 填充符的词表下标
        self.confidence = 1.0 - smoothing  # 留给正确词的目标概率，如 0.9
        self.smoothing = smoothing  # 分给其他词的平滑概率总和，如 0.1
        self.size = size  # 目标语言词表大小
        self.true_dist = None

    def forward(self, x, target):
        # x: (batch * seq_len, vocab_size) 的对数概率；target: (batch * seq_len,)
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        # 减 2 是扣掉正确词本身和 <blank> 填充符这两个位置
        true_dist.fill_(self.smoothing / (self.size - 2))
        # 在正确词对应的列填上置信度 confidence
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        # <blank> 填充符那一列的概率设为 0
        true_dist[:, self.padding_idx] = 0
        # 如果某个位置的真实标签本身就是 <blank>，把整行分布清零，不计入损失
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        self.true_dist = true_dist
        return self.criterion(x, true_dist.clone().detach())


# %% [markdown] id="jCxUrlUyTsqK"
#
# > 下图展示了平滑后的目标概率是怎么按置信度分给词表各个位置的（其中第 0 列是填充符 `<blank>`，第 2
# > 行的真实目标本身也是填充符，所以这两处的概率都被设成了 0）。

# %% id="EZtKaaQNTsqK"
# 标签平滑目标分布可视化示例。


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
# > 当模型对某个词的预测概率特别高、过于自信时，标签平滑反而会拉高损失来惩罚它，防止模型把输出 logits 推得无穷大。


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
# > 我们先从一个简单的复制任务开始：从一个小词表里随机生成一串输入数字，目标是让模型原样输出这串数字。
#
# #### 深入解析：先用合成小任务验一下代码（序列复制与序列反转）
#
# 跑大型数据集之前，先造一个几秒钟就能训完的合成任务，最容易查出掩码、位置编码或损失函数里的 bug：
#
# - 下面的**定长复制任务**词表大小 $V=11$（`0` 当填充符，有效数字是 `1..10`），每条随机序列长度固定为
#   10，开头第一位固定填 `1`。因为输入和目标一模一样，模型只要学会靠位置编码和交叉注意力把每个位置对上号，就能把数字逐个抄过来。
# - pi-tau 则测试了一个**变长序列反转任务**：随机生成长度为 $8 \sim 16$ 的数字序列，目标是把顺序倒过来，再在首尾包上
#   `<START>` 和 `<END>`。因为每条样本长度不同，`DataLoader` 的 `collate_fn` 用
#   `pad_sequence(..., batch_first=True, padding_value=pad_idx)`
#   把短句子补齐到**当前批次最长句子**的长度；另外源句子和目标句子共用同一个词表，可以直接共享词嵌入矩阵省掉一半嵌入参数，算损失时忽略
#   `pad_idx` 位置即可。

# %% [markdown] id="jJa-89_pTsqK"
# ## 合成数据


# %% id="g1aTxeqqTsqK"
def data_gen(V, batch_size, nbatches, device="cpu"):
    "生成源序列与目标序列相同的随机数据批次，用于复制任务。"
    for i in range(nbatches):
        data = torch.randint(1, V, size=(batch_size, 10), device=device)
        data[:, 0] = 1  # 第 0 列统一设为起始符 1
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()
        yield Batch(src, tgt, 0)


# %% [markdown] id="XTXwD9hUTsqK"
# ## 损失计算


# %% id="3J8EJm87TsqK"
class SimpleLossCompute:
    "把解码器输出送入 generator 转成对数概率，再计算归一化损失。"

    def __init__(self, generator, criterion):
        self.generator = generator
        self.criterion = criterion

    def __call__(self, x, y, norm):
        # generator 输出对数概率: (batch, seq_len, vocab_size)
        x = self.generator(x)
        # 展平成二维后算总损失，再除以有效 token 数 norm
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
# > 为简单起见，这里用贪心解码（每步直接取概率最大的那个 token）来生成预测序列。
# %% id="N2UOpnT3bIyU"
def greedy_decode(model, src, src_mask, max_len, start_symbol):
    # 先跑一次编码器，得到源句子表示 memory: (1, src_len, d_model)
    memory = model.encode(src, src_mask)
    # 解码器输入初始化为单个起始符: (1, 1)
    ys = torch.zeros(1, 1).fill_(start_symbol).type_as(src.data)
    for i in range(max_len - 1):
        out = model.decode(
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        # 取最后一个位置的对数概率，选出概率最大的下一个 token
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        # 把新生成的 token 拼到已生成序列末尾，进入下一步自回归解码
        ys = torch.cat(
            [ys, torch.zeros(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )
    return ys


# %% id="qgIZ2yEtdYwe" tags=[]
# 训练并测试上面的序列复制小任务。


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
# > 下面用 Multi30k 德语-英语翻译数据集跑一个真实的机器翻译任务。这个数据集比论文里的 WMT 小得多（训练集约
# > 29,000 个句子对），但足够把整套系统跑通。由于数据量不大，一个中等规模的 Transformer（4 到 6
# > 层、约千万级参数）在单张现代 GPU 甚至笔记本上训十几分钟，就能翻出挺像样的英文句子。代码里也一并写好了多卡分布式数据并行（DDP）训练，方便在多
# > GPU 机器上加速。

# %% [markdown] id="8y9dpfolTsqL" tags=[]
# ## 数据加载
#
# > 我们用 spaCy 给德语和英语分词（tokenization，把句子拆成一个个 token，即词或标点），
# > 再扫一遍数据集建好源语言和目标语言词表。
#
# > **环境适配说明：解决 `torchtext.datasets.Multi30k` 下载报错与 PyTorch 2.x 兼容问题**
# >
# > 原版代码用 `torchtext.datasets.Multi30k` 下载数据，现在直接跑会踩两个坑：
# >
# > 1. **测试集下载链接失效导致报错**：旧版 `torchtext` 里写死了英国谢菲尔德大学服务器
# >    （`quest.dcs.shef.ac.uk`）的测试集地址。这台服务器早就关停了，返回的内容不是合法压缩包，遍历
# >    `train + val + test` 时会直接报
# >    `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x80`（见社区常见报错
# >    `mcxiaoxiao/annotated-transformer-Chinese#1`）。
# > 2. **`torchtext` 已停止维护**：从 PyTorch 2.4 开始，`torchtext` 和旧版 `torchdata`
# >    已被官方移除，现在的 Google Colab 默认也不再安装它们。
# >
# > 为了彻底绕开这两个坑，下面直接写了一个 40 行左右的纯 Python `Vocab` 类（完全兼容原版
# > `vocab[token]`、`vocab(tokens)`、`lookup_tokens`、`get_stoi`、`get_itos` 和
# > `set_default_index` 接口），并直接从 Multi30k 官方 GitHub 仓库拉取 UTF-8 编码的 `.gz`
# > 语料文件（缓存在本地 `.data/multi30k/` 目录），不装 `torchtext` 也能直接加载
# > `train`、`valid`、`test` 全部三个数据集划分。


# %%
class Vocab:
    """兼容 torchtext.vocab 常用接口的纯 Python 词表类。"""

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
    """遍历分词结果迭代器，统计词频并构建 Vocab 词表。"""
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
    """从 Multi30k 官方仓库下载并读取 UTF-8 编码的德英平行语料。"""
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
# 加载德语和英语的 spaCy 分词模型；如果本地还没装就自动下载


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
    # 保存在全局变量里，方便后面的训练和推理小节直接调用
    spacy_de, spacy_en = show_example(load_tokenizers)
    vocab_src, vocab_tgt = show_example(load_vocab, args=[spacy_de, spacy_en])


# %% [markdown] id="-l-TFwzfTsqL"
#
# > 怎么分批对训练速度影响非常大。最理想的情况是每个批次里的句子长短差不多，这样补上去的填充符（padding）最少。下面先写出常规的数据整理函数
# > `collate_batch` 和 `DataLoader`，紧接着再演示怎样用按长度分桶的 `BatchSampler` 把多余的填充砍掉大半。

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
    bs_id = torch.tensor([0], device=device)  # <s> 起始符 ID
    eos_id = torch.tensor([1], device=device)  # </s> 结束符 ID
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
        # 句子超长时截断，并在末尾保留结束符 </s>
        if len(processed_src) > max_padding:
            processed_src = torch.cat(
                [processed_src[: max_padding - 1], eos_id], 0
            )
        if len(processed_tgt) > max_padding:
            processed_tgt = torch.cat(
                [processed_tgt[: max_padding - 1], eos_id], 0
            )
        # 右侧补 pad_id（即 <blank>）到统一长度 max_padding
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
# 上面的 `collate_batch` 把所有句子都补齐到了固定长度 `max_padding`。就算改用 `pad_sequence`
# 只补齐到**当前批次里最长那句话**的长度，如果完全随机抽样组批，只要一个批次里混进一条 40 个词的长句，同批里
# 8 个词的短句也得跟着补 32 个 `<blank>` 填充符。自注意力的计算量是序列长度的平方
# $O(T^2)$，这些填充位会白白浪费大量显存和算力。
#
# 既想少填空白，又不想打乱随机梯度下降的随机性，可以用 pi-tau 这种**候选池排序采样器（`BatchSampler`）**：
#
# 1. 初始化时传入每条句子的长度列表 `lengths` 和批次大小 `batch_size`。
# 2. 每个 epoch 开始时先把全部样本下标随机打乱（`random.shuffle(indices)`），然后每次切出
#    `100 * batch_size` 条样本放进候选池 `pool`，**只在池子内部按长度排序**，再按 `batch_size`
#    一段段切成紧凑的批次。
# 3. 为什么不干脆把整个数据集一次性按长度排好序？因为那样每个 epoch
#    凑出来的批次都一模一样，会影响模型的泛化效果（更讲究的做法还可以把池子里切好的批次顺序再打乱一下）。用
#    100 倍批次大小的滑动池，每轮都会重新洗牌，同时又能保证同一个批次里的句子长短差不多。顺便实现
#    `__len__` 方法后，外面照样能直接调 `len(dataloader)`。
#
# 建 `DataLoader` 时，直接传 `batch_sampler=BatchSampler(lengths, batch_size)`
# （用来代替原来的
# `batch_size`、`shuffle` 和 `drop_last` 参数）。下面我们在 Multi30k
# 训练集上实测一下，看看平均每条句子要补多少个填充 token：


# %%
class BatchSampler:
    """先打乱再在候选池内按长度排序的批次采样器（来自 pi-tau）。"""

    def __init__(self, lengths, batch_size):
        self.lengths = lengths
        self.batch_size = batch_size

    def __iter__(self):
        size = len(self.lengths)
        indices = list(range(size))
        random.shuffle(indices)

        step = 100 * self.batch_size
        for i in range(0, size, step):
            # 每次截取 100 * batch_size 的候选池，只在池内按句子长度排序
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
    """在 Multi30k 训练集上对比随机组批与按长度分桶的平均填充 token 数。"""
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
    # 直接用源句字符数近似词数来排序，省去预先分词的开销（与 pi-tau 做法一致）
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
    # 多卡分布式训练时用 DDP 包装模型；单卡或 CPU 直接使用原模型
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
# > 模型训好之后就可以解码看翻译效果了。Multi30k
# > 数据集不大，句式也相对集中，哪怕只用最简单的贪心解码，在验证集上翻出来的句子也已经挺准了。

# %% [markdown] id="L50i0iEXTsqN"
# # 附加组件：BPE、搜索与模型权重平均

# %% [markdown] id="NBx1C2_NTsqN"
#
# > 到这里，Transformer 模型本身的核心代码就全部讲完了。还有四个常用的扩展功能上面没有展开写，不过在
# > [OpenNMT-py](https://github.com/opennmt/opennmt-py) 里都已经实现好了：

# %% [markdown] id="UpqV1mWnTsqN"
#
# > 1) **BPE / Word-piece 子词切分**：可以先用分词库把文本拆成子词（subword）单元，比如 Rico
# > Sennrich 的 [subword-nmt](https://github.com/rsennrich/subword-nmt)。
# > 切完之后训练语料会长下面这样（既能把词表大小控制住，又不会因为德语长复合词或生僻词冒出一堆
# > `<unk>`）：

# %% [markdown] id="hwJ_9J0BTsqN"
# ▁Die ▁Protokoll datei ▁kann ▁ heimlich ▁per ▁E - Mail ▁oder ▁FTP
# ▁an ▁einen ▁bestimmte n ▁Empfänger ▁gesendet ▁werden .

# %% [markdown] id="9HwejYkpTsqN"
#
# > 2) **共享词嵌入权重（Shared Embeddings）**：英语与德语、法语同属拉丁字母体系，共享大量词根与子词；用
# > BPE 让源语言和目标语言共用同一个词表后，可以让源语言嵌入层、目标语言嵌入层和输出层的线性投影共用同一份权重矩阵
# > （若是中英翻译这类字形几乎不重叠的语种，源语言和目标语言一般不共享词表，但目标嵌入层与输出投影层依然可以共享权重），详见
# > [(Press & Wolf, 2016)](https://arxiv.org/abs/1608.05859)。
# > 在我们的代码里只要两行就能绑上（注：原版英文代码里写成了
# > `tgt_embeddings` 和 `generator.lut`，这里已修正为实际属性名）：

# %% id="tb3j3CYLTsqN" tags=[]
if False:
    model.src_embed[0].lut.weight = model.tgt_embed[0].lut.weight
    model.generator.proj.weight = model.tgt_embed[0].lut.weight


# %% [markdown] id="xDKJsSwRTsqN"
#
# > 3) **束搜索（Beam Search）**：贪心解码每一步只留概率最高的那一个词，容易错过全局最优；束搜索在每一步同时保留总得分最高的
# > $k$ 条候选译文前缀，写起来状态管理稍微绕一点，完整的 PyTorch 实现可以直接看
# > [OpenNMT-py](https://github.com/OpenNMT/OpenNMT-py/)。

# %% [markdown] id="wf3vVYGZTsqN"
#
# > 4) **模型权重平均（Model Averaging）**：原论文把训练最后保存的 $k$
# > 个检查点（checkpoint）参数取平均，不增加任何推理开销就能拿到类似多模型集成的效果。如果手头存了几个检查点模型，训完后直接这样求平均就行：


# %% id="hAFEa78JokDB"
def average(model, models):
    "把多个检查点模型的参数求平均，写入目标 model。"
    with torch.no_grad():
        # 逐个对齐目标模型与各检查点模型的同名参数张量，求均值后原地拷贝
        for ps in zip(*[m.parameters() for m in [model] + models]):
            ps[0].copy_(torch.stack(ps[1:]).sum(dim=0) / len(ps[1:]))


# %% [markdown] id="Kz5BYJ9sTsqO"
# # 实验结果
#
# 在 WMT 2014 英语-德语翻译任务上，大型 Transformer（表 2 中的 Transformer
# (big)）比此前报道的所有最佳模型（包括集成模型）高出 2.0 个 BLEU 以上，把最高 BLEU 记录刷新到了
# 28.4。该模型的配置列在表 3 最后一行，用 8 张 P100 GPU 训练了 3.5 天。就连我们的基础模型（base
# model）也超过了此前发表的所有单模型和集成模型，而训练开销只有那些竞争模型的一小部分。
#
# 在 WMT 2014 英语-法语翻译任务上，我们的大模型拿到了 41.0 的 BLEU
# 分数，超过此前发表的所有单模型，而训练成本不到此前最佳模型的 $1/4$。训练英语-法语的 Transformer (big)
# 时，dropout 比例取 $P_{\text{drop}} = 0.1$，而不是英德任务里的 $0.3$。

# %% [markdown]
# ![](images/results.png)

# %% [markdown] id="cPcnsHvQTsqO"
#
# > 加上上一节提到的几个附加功能后，OpenNMT-py 的复现版在 WMT 英德任务上可以跑到 26.9
# > BLEU。下面加载我们刚刚在 Multi30k 上训好的模型权重，抽几条验证集句子看看实际翻译效果。

# %%
# 加载验证集和训好的模型，打印几条真实的德译英结果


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
        # 贪心解码，并在第一个结束符 </s> 处截断输出文本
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
# > 哪怕只用贪心解码，翻出来的英文看着也挺通顺了。我们还可以把每一层、每个注意力头的权重画成热力图，直观看看编码器和解码器内部到底在关注哪些词。


# %%
def mtx2df(m, max_row, max_col, row_tokens, col_tokens):
    "把二维注意力权重矩阵转成带行列词标签的 DataFrame，方便 Altair 画热力图。"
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
    "从 check_outputs 返回的样本元组中取出模型解码出的目标词列表（截断到 </s>）。"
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
    # 行和列都是模型解码生成的目标词（呈现下三角因果注意力结构）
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
    # 行（Query）是解码生成的英文目标词，列（Key）是输入的德语源词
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
# 原论文为了做机器翻译，设计了完整的**编码器-解码器（Encoder-Decoder）**结构。后来大家发现，只拆出其中一半来用同样非常强。结合
# pi-tau 文末的总结，可以很清楚地看出这三种路线各自适合什么场景，以及它们在层间信息交互上的关键差别：
#
# 1. **仅编码器（Encoder-only，如 BERT、ViT）**：如果任务不需要自回归地逐词生成变长序列，
#    只是想给整段输入提取上下文表示，只留编码器并去掉因果掩码就行。比如
#    **BERT** 让每个位置的 token 在每一层都能同时看到前后所有词，适合做分类、序列标注和句子匹配；**Vision
#    Transformer (ViT)** 把图片切成固定大小的小方块（patch），过一层线性映射再加位置编码，直接当成 token
#    序列喂给编码器做图像识别。
# 2. **仅解码器（Decoder-only，如 GPT
#    系列与现在主流的大语言模型）**：不再区分编码器和解码器，直接把输入提示词（Prompt）
#    和要生成的文本拼成同一条序列，从头到尾只用带因果掩码的自注意力层逐个预测下一个
#    token。
# 3. **为什么仅解码器架构反而更适合通用生成任务？**
#    回头看标准的编码器-解码器结构（可对照第一部分的完整架构图）：不管解码器在第 1 层还是第 6 层，它的交叉注意力读到的
#    `memory`
#    永远只是**编码器最后一层算出来的最终输出**（$Q$ 来自解码器当前层，$K$ 和 $V$
#    固定来自编码器顶层）。也就是说，解码器的浅层看不到编码器浅层保留下来的词法或局部细节——除非像 U-Net
#    那样给同层的编码器和解码器拉一条跨层连线，或者把编码器每一层的输出拼起来降维后再喂给解码器。
#    而在**仅解码器（Decoder-only）**模型里，输入提示词和生成文本走的是同一摞自注意力层：在第
#    $l$ 层生成新 token 时，它直接就能关注到输入提示词在第 $l$
#    层的表示——从底层的局部特征到顶层的抽象语义，**每一个层级都能直接对齐交互**。结构更简单，跨层信息交互反而更充分。

# %% [markdown] id="nSseuCcATsqO"
# # 结语
#
# 希望这份代码和批注能对你的研究与实践有所帮助。如果发现任何问题，欢迎随时反馈交流。
#
# 祝好，
# Sasha Rush、Austin Huang、Suraj Subramanian、Jonathan Sum、Khalid Almubarak、
# Stella Biderman
#
# ---
#
# > **中文融合版致谢与参考文献**
# >
# > 本文基于哈佛 NLP 团队的 *The Annotated Transformer*
# > [(原文)](http://nlp.seas.harvard.edu/annotated-transformer/)，
# > 融入了 pi-tau *An Even More Annotated Transformer*
# > [(原文)](https://pi-tau.github.io/posts/transformer/)
# > 中的数学推导、掩码细节与按长度分桶采样方法，并针对 PyTorch 2.x 与现代 Colab 环境去掉了已弃用的
# > `torchtext` 依赖。文中涉及的主要论文如下：
# >
# > - **Transformer 原论文**：Ashish Vaswani et al., *Attention Is All You Need*
# >   [(2017)](https://arxiv.org/abs/1706.03762)
# > - **Pre-LN 与 Post-LN 梯度与预热分析**：Ruibin Xiong et al., *On Layer
# >   Normalization in the Transformer Architecture*
# >   [(2020)](https://arxiv.org/abs/2002.04745)
# > - **输入与输出词嵌入权重共享**：Ofir Press & Lior Wolf, *Using the Output
# >   Embedding to Improve Language Models*
# >   [(2016)](https://arxiv.org/abs/1608.05859)
# > - **标签平滑正则化**：Christian Szegedy et al., *Rethinking the Inception
# >   Architecture for Computer Vision*
# >   [(2015)](https://arxiv.org/abs/1512.00567)
# > - **语音任务中的卷积前馈块**：Yi Ren et al., *FastSpeech: Fast, Robust and
# >   Controllable Text to Speech* [(2019)](https://arxiv.org/abs/1905.09263)
