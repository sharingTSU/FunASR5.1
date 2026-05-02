#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
热词对比测试脚本
对比同一个音频文件在有无热词时的转写结果，并展示热词处理的完整过程

运行模式:
1. 纯分析模式 (默认): 展示完整技术流程，不依赖外部包
2. 实际测试模式: 需要 FunASR 环境和本地模型
"""

import os
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_separator(title=""):
    """打印分隔线"""
    print("\n" + "=" * 80)
    if title:
        print(f"  {title}")
        print("=" * 80)


class HotwordTechnicalAnalyzer:
    """
    热词增强技术分析器
    基于 FunASR 源码分析，展示热词处理的完整技术流程
    """
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_hotword_pipeline(self):
        """
        分析热词处理的完整流水线
        基于 FunASR 源码: 
        - funasr/models/contextual_paraformer/model.py
        - funasr/models/seaco_paraformer/model.py
        - funasr/models/contextual_paraformer/decoder.py
        """
        
        print_separator("热词增强技术完整流程分析")
        
        print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                        热词处理完整技术架构                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  【输入层】                                                                   │
│  ┌──────────────┐                    ┌──────────────┐                        │
│  │   音频输入    │                    │   热词列表    │                        │
│  │  (WAV/PCM)   │                    │  (三种格式)   │                        │
│  └──────┬───────┘                    └──────┬───────┘                        │
│         │                                   │                                  │
│         ▼                                   ▼                                  │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │  热词列表支持的三种输入格式 (generate_hotwords_list 函数)    │            │
│  │                                                               │            │
│  │  格式1: 本地 .txt 文件                                        │            │
│  │    示例: hotwords.txt                                          │            │
│  │    内容: 每行一个热词，可选权重                                 │            │
│  │      阿里巴巴 20                                                │            │
│  │      通义实验室 30                                              │            │
│  │                                                               │            │
│  │  格式2: URL 地址                                               │            │
│  │    示例: https://example.com/hotwords.txt                      │            │
│  │    处理: 自动下载到临时目录后解析                                │            │
│  │                                                               │            │
│  │  格式3: 空格分隔的字符串                                        │            │
│  │    示例: "国务院 邓郁松 市场经济研究所"                          │            │
│  │    处理: 按空格分割为热词列表                                   │            │
│  └─────────────────────────────────────────────────────────────┘            │
│         │                                   │                                  │
│         ▼                                   ▼                                  │
│  【特征提取层】                         【文本预处理层】                        │
│  音频 -> FBank 特征                   热词 -> Token IDs                        │
│  形状: (batch, time, 80)              形状: (num_hotwords, max_len)          │
│         │                                   │                                  │
│         ▼                                   ▼                                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                           【编码层】                                       │ │
│  │                                                                           │ │
│  │  音频编码器 (Encoder)                    热词编码器 (Bias Encoder)         │ │
│  │  ┌─────────────────────────┐            ┌─────────────────────────┐      │ │
│  │  │ FBank -> Conformer ->  │            │ Token IDs -> Embedding  │      │ │
│  │  │ 声学表示 (encoder_out)  │            │ -> LSTM -> 热词表示     │      │ │
│  │  │ 形状: (batch, time, 512)│            │ 形状: (num_hotwords, 256)│      │ │
│  │  └─────────────────────────┘            └─────────────────────────┘      │ │
│  │                                                                           │ │
│  │  热词编码核心代码 (_hotword_representation 函数):                         │ │
│  │  ------------------------------------------------------------------------ │ │
│  │  Step 1: Token IDs -> Embedding                                          │ │
│  │    hw_embed = self.decoder.embed(hotword_pad)                           │ │
│  │    形状: (num_hotwords, max_hotword_len, embed_dim)                     │ │
│  │                                                                           │ │
│  │  Step 2: PackedSequence 处理变长序列                                     │ │
│  │    hw_embed = pack_padded_sequence(hw_embed, hotword_lengths, ...)     │ │
│  │    这是 LSTM 处理变长序列的标准做法                                       │ │
│  │                                                                           │ │
│  │  Step 3: LSTM 编码                                                       │ │
│  │    packed_rnn_output, _ = self.bias_encoder(hw_embed)                  │ │
│  │    - ContextualParaformer: 1 层 LSTM                                    │ │
│  │    - SeacoParaformer: 2 层 LSTM                                         │ │
│  │                                                                           │ │
│  │  Step 4: 取最后有效时间步作为热词的整体表示                               │ │
│  │    selected = hw_hidden[batch_indices, hotword_lengths - 1]             │ │
│  │    每个热词被压缩为一个向量 (256 维)                                      │ │
│  │                                                                           │ │
│  │  数学原理:                                                                │ │
│  │    对于热词序列 [w_1, w_2, ..., w_T]:                                   │ │
│  │    e_i = Embedding(w_i)           # 嵌入向量                             │ │
│  │    h_i, c_i = LSTM(e_i, h_{i-1}, c_{i-1})  # LSTM 状态                 │ │
│  │    hotword_vec = h_T              # 最后时间步的隐藏状态                 │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│         │                                                                     │
│         ▼                                                                     │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                           【解码层】                                       │ │
│  │                                                                           │ │
│  │  【基础解码流程】                                                         │ │
│  │  Step 1: Predictor 预测 token 数量                                       │ │
│  │    pre_acoustic_embeds, pre_token_length = predictor(encoder_out)       │ │
│  │                                                                           │ │
│  │  Step 2: Decoder 生成 token                                               │ │
│  │    decoder_out = decoder(encoder_out, pre_acoustic_embeds)               │ │
│  │                                                                           │ │
│  │  ======================================================================== │ │
│  │                                                                           │ │
│  │  【热词融合 - ContextualParaformer 方式】                                 │ │
│  │  核心代码位置: funasr/models/contextual_paraformer/decoder.py:254       │ │
│  │                                                                           │ │
│  │  Step 1: 准备热词的 attention mask                                       │ │
│  │    contextual_mask = sequence_mask(contextual_length)                    │ │
│  │                                                                           │ │
│  │  Step 2: Cross-Attention with 热词                                       │ │
│  │    cx = bias_decoder(x_self_attn, contextual_info, contextual_mask)      │ │
│  │    - Query (Q): 解码器自注意力输出 (x_self_attn)                        │ │
│  │    - Key (K): 热词表示 (contextual_info)                                 │ │
│  │    - Value (V): 热词表示 (contextual_info)                               │ │
│  │                                                                           │ │
│  │  Step 3: 输出融合                                                         │ │
│  │    x = concat([x_src_attn, cx * clas_scale])  # 拼接                    │ │
│  │    x = bias_output(x)  # 1x1 卷积降维: 2*D -> D                         │ │
│  │    x = x_self_attn + dropout(x)  # 残差连接                             │ │
│  │                                                                           │ │
│  │  关键参数:                                                                │ │
│  │    - clas_scale: 热词权重缩放因子，默认 1.0                              │ │
│  │    - 越大表示热词的影响越强                                               │ │
│  │                                                                           │ │
│  │  ======================================================================== │ │
│  │                                                                           │ │
│  │  【热词融合 - SeacoParaformer 增强方式】                                  │ │
│  │  核心代码位置: funasr/models/seaco_paraformer/model.py:234              │ │
│  │                                                                           │ │
│  │  SeacoParaformer 相比 ContextualParaformer 有三大创新:                   │ │
│  │                                                                           │ │
│  │  ┌─────────────────────────────────────────────────────────────────┐    │ │
│  │  │ 创新1: ASF (Adaptive Score Filtering) 自适应过滤                 │    │ │
│  │  │                                                                   │    │ │
│  │  │  问题: 当热词列表很大时（如数千个），全部参与计算会很耗时         │    │ │
│  │  │       而且不相关的热词会产生干扰                                   │    │ │
│  │  │                                                                   │    │ │
│  │  │  解决:                                                           │    │ │
│  │  │    Step 1: 计算热词相关性分数                                     │    │ │
│  │  │      hotword_scores = seaco_decoder.forward_asf6(...)           │    │ │
│  │  │      形状: (batch, decode_len, num_hotwords)                     │    │ │
│  │  │                                                                   │    │ │
│  │  │    Step 2: 聚合分数并选择 top-N                                  │    │ │
│  │  │      hotword_scores = hotword_scores[0].sum(0).sum(0)           │    │ │
│  │  │      dec_filter = topk(hotword_scores, nfilter)  # 默认 50       │    │ │
│  │  │                                                                   │    │ │
│  │  │    Step 3: 过滤热词表示                                           │    │ │
│  │  │      selected = selected[add_filter]  # 只保留相关热词            │    │ │
│  │  │                                                                   │    │ │
│  │  │  效果:                                                           │    │ │
│  │  │    - 减少计算量                                                   │    │ │
│  │  │    - 避免不相关热词的干扰                                         │    │ │
│  │  └─────────────────────────────────────────────────────────────────┘    │ │
│  │                                                                           │ │
│  │  ┌─────────────────────────────────────────────────────────────────┐    │ │
│  │  │ 创新2: SeACo (Semantic-Assisted Contrastive learning)           │    │ │
│  │  │                                                                   │    │ │
│  │  │  问题: 单一的 cross-attention 可能无法充分捕捉热词语义            │    │ │
│  │  │                                                                   │    │ │
│  │  │  解决: 从两个层面计算热词匹配                                     │    │ │
│  │  │                                                                   │    │ │
│  │  │    层面1: CIF 注意力 (声学层面)                                   │    │ │
│  │  │      cif_attended = seaco_decoder(contextual_info,              │    │ │
│  │  │                                    pre_acoustic_embeds)           │    │ │
│  │  │      - 声学嵌入与热词的匹配                                       │    │ │
│  │  │                                                                   │    │ │
│  │  │    层面2: Decoder 注意力 (语义层面)                               │    │ │
│  │  │      dec_attended = seaco_decoder(contextual_info,              │    │ │
│  │  │                                    decoder_hidden)                │    │ │
│  │  │      - 语义嵌入与热词的匹配                                       │    │ │
│  │  │                                                                   │    │ │
│  │  │    融合:                                                          │    │ │
│  │  │      merged = cif_attended + dec_attended                        │    │ │
│  │  │      dha_output = hotword_output_layer(merged)                   │    │ │
│  │  │      dha_pred = log_softmax(dha_output)                          │    │ │
│  │  │                                                                   │    │ │
│  │  │  优势:                                                           │    │ │
│  │  │    - 声学层面: 捕捉发音相似性                                    │    │ │
│  │  │    - 语义层面: 捕捉上下文相关性                                  │    │ │
│  │  │    - 双重匹配提高热词识别准确率                                   │    │ │
│  │  └─────────────────────────────────────────────────────────────────┘    │ │
│  │                                                                           │ │
│  │  ┌─────────────────────────────────────────────────────────────────┐    │ │
│  │  │ 创新3: NO_BIAS 动态决策机制                                      │    │ │
│  │  │                                                                   │    │ │
│  │  │  问题: 不是每个位置都需要热词增强                                 │    │ │
│  │  │       过度增强会产生副作用（如错误的字符替换）                    │    │ │
│  │  │                                                                   │    │ │
│  │  │  解决: 引入特殊的 NO_BIAS token                                   │    │ │
│  │  │                                                                   │    │ │
│  │  │    NO_BIAS token:                                                │    │ │
│  │  │      - ID: 8377 (词表中的特殊位置)                               │    │ │
│  │  │      - 含义: 当前位置不需要热词增强                               │    │ │
│  │  │                                                                   │    │ │
│  │  │    动态融合流程:                                                 │    │ │
│  │  │      Step 1: 预测每个位置的 token                                │    │ │
│  │  │        dha_ids = dha_output.max(-1)[-1]                         │    │ │
│  │  │                                                                   │    │ │
│  │  │      Step 2: 生成 mask                                           │    │ │
│  │  │        dha_mask = (dha_ids == NO_BIAS_ID).int().unsqueeze(-1)  │    │ │
│  │  │        - mask=1: 不需要热词 (NO_BIAS)                           │    │ │
│  │  │        - mask=0: 需要热词                                        │    │ │
│  │  │                                                                   │    │ │
│  │  │      Step 3: 计算融合系数                                         │    │ │
│  │  │        lmbd = seaco_weight  # 热词权重，默认 1.0                 │    │ │
│  │  │        a = (1 - lmbd) / lmbd                                     │    │ │
│  │  │        b = 1 / lmbd                                               │    │ │
│  │  │        dha_mask = (dha_mask + a) / b                             │    │ │
│  │  │                                                                   │    │ │
│  │  │      Step 4: 最终融合                                             │    │ │
│  │  │        logits = decoder_pred * dha_mask + dha_pred * (1-dha_mask)│    │ │
│  │  │                                                                   │    │ │
│  │  │    等价于:                                                        │    │ │
│  │  │      - 如果预测为 NO_BIAS: logits = decoder_pred * 1 + ... = decoder_pred│ │
│  │  │      - 如果预测为热词相关: logits = decoder_pred * (1-lmbd) + dha_pred * lmbd│ │
│  │  │                                                                   │    │ │
│  │  │  优势:                                                           │    │ │
│  │  │    - 每个位置独立决策是否使用热词                                 │    │ │
│  │  │    - 避免过度增强导致的副作用                                     │    │ │
│  │  │    - 模型自动学习何时使用热词                                     │    │ │
│  │  └─────────────────────────────────────────────────────────────────┘    │ │
│  │                                                                           │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│         │                                                                     │
│         ▼                                                                     │
│  【输出层】                                                                   │
│  Token IDs -> tokens -> 后处理 -> 最终文本                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
        """)
    
    def demonstrate_with_example(self):
        """
        使用具体示例演示热词处理过程
        """
        
        print_separator("热词处理过程示例演示")
        
        print("""
【示例场景】
假设我们有以下测试配置:
- 测试音频: 包含语音 "国务院发展研究中心市场经济研究所副所长邓郁松认为"
- 热词列表: 
  1. 国务院发展研究中心
  2. 市场经济研究所
  3. 邓郁松

【预期效果】
- 无热词时: 可能识别为 "国务院发展研究中心市场经济研究所副所长邓玉松认为"
  (人名 "郁" 被误识别为同音字 "玉")
- 有热词时: 正确识别为 "国务院发展研究中心市场经济研究所副所长邓郁松认为"
        """)
        
        print("""
【Step 1: 热词文本 -> Token IDs】

假设词表映射 (简化示例):
  国 -> 1001, 务 -> 1002, 院 -> 1003, 发 -> 1004, 展 -> 1005
  研 -> 1006, 究 -> 1007, 中 -> 1008, 心 -> 1009
  市 -> 2001, 场 -> 2002, 经 -> 2003, 济 -> 2004, 所 -> 2005
  邓 -> 3001, 郁 -> 3002, 松 -> 3003
  <s> (SOS) -> 1

处理结果:
  热词0 "国务院发展研究中心" (9个字符):
    Token IDs: [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
  
  热词1 "市场经济研究所" (7个字符):
    Token IDs: [2001, 2002, 2003, 2004, 1006, 1007, 2005]
  
  热词2 "邓郁松" (3个字符):
    Token IDs: [3001, 3002, 3003]
  
  热词3 "<s>" (SOS token):
    Token IDs: [1]
        """)
        
        print("""
【Step 2: Padding 为统一张量】

为了批处理，需要将不同长度的热词填充为相同长度:

hotword_pad (形状: 4 x 9, 填充值为 0):
  [
    [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009],  # 国务院发展研究中心 (无填充)
    [2001, 2002, 2003, 2004, 1006, 1007, 2005, 0, 0],         # 市场经济研究所 (填充2个0)
    [3001, 3002, 3003, 0, 0, 0, 0, 0, 0],                     # 邓郁松 (填充6个0)
    [1, 0, 0, 0, 0, 0, 0, 0, 0],                                # <s> (填充8个0)
  ]

hotword_lengths (记录每个热词的实际长度):
  [9, 7, 3, 1]
        """)
        
        print("""
【Step 3: Embedding 层映射】

将 Token ID 映射为连续向量:
  公式: hw_embed = decoder.embed(hotword_pad)

假设嵌入维度为 256:
  输出形状: (4, 9, 256)
    - 4 个热词
    - 每个最多 9 个字符
    - 每个字符 256 维向量

对于热词2 "邓郁松":
  Token IDs: [3001, 3002, 3003, 0, 0, 0, 0, 0, 0]
  嵌入后:  [vec_3001, vec_3002, vec_3003, vec_0, vec_0, ..., vec_0]
           (每个 vec 是 256 维向量)
        """)
        
        print("""
【Step 4: LSTM 编码】

使用 PackedSequence 处理变长序列，避免填充位置的无效计算:

Step 4.1: PackedSequence 打包
  packed_hw_embed = pack_padded_sequence(
      hw_embed, 
      hotword_lengths,  # [9, 7, 3, 1]
      batch_first=True,
      enforce_sorted=False
  )

Step 4.2: LSTM 前向传播
  packed_rnn_output, (h_n, c_n) = bias_encoder(packed_hw_embed)
  
  对于 SeacoParaformer:
    - 2 层 LSTM
    - 每层 256 个隐藏单元

Step 4.3: 解包
  rnn_output, _ = pad_packed_sequence(packed_rnn_output, batch_first=True)
  形状: (4, 9, 256)
        """)
        
        print("""
【Step 5: 取最后有效时间步作为热词表示】

这是关键步骤：每个热词被压缩为一个向量

公式: selected = rnn_output[batch_indices, hotword_lengths - 1]

具体计算:
  热词0 (长度9): 索引 = 9 - 1 = 8
    selected[0] = rnn_output[0, 8, :]  # 形状: (256,)
  
  热词1 (长度7): 索引 = 7 - 1 = 6
    selected[1] = rnn_output[1, 6, :]  # 形状: (256,)
  
  热词2 (长度3): 索引 = 3 - 1 = 2
    selected[2] = rnn_output[2, 2, :]  # 形状: (256,)
  
  热词3 (长度1): 索引 = 1 - 1 = 0
    selected[3] = rnn_output[3, 0, :]  # 形状: (256,)

最终 selected 形状: (4, 256)
  - 4 个热词
  - 每个热词被编码为 256 维向量
        """)
        
        print("""
【Step 6: 解码时的热词融合】

在解码每个位置时，模型会:

1. 计算当前解码器状态与 4 个热词向量的注意力权重:
   attention_weights = softmax(Q*K^T / sqrt(d_k))
   
   当解码到人名位置 "邓郁松" 时:
   - 热词2 "邓郁松" 的注意力权重会很高
   - 其他热词的注意力权重会较低

2. 使用注意力权重加权热词向量:
   context = sum(attention_weights * hotword_vectors)

3. 影响当前字符的预测概率:
   - 字符 "郁" (ID=3002) 的概率会被提升
   - 同音字 "玉" 的概率相对降低

4. 对于 SeacoParaformer 的 NO_BIAS 机制:
   - 模型会预测当前位置是否需要热词增强
   - 如果预测为 NO_BIAS，则不使用热词信息
   - 这避免了在非热词位置的错误增强
        """)
    
    def compare_architectures(self):
        """
        对比 ContextualParaformer 和 SeacoParaformer
        """
        
        print_separator("两代热词增强模型对比")
        
        print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│              ContextualParaformer vs SeacoParaformer                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│ 【共同特点】                                                                 │
│   ✓ 都使用 Bias Encoder (LSTM) 对热词进行编码                              │
│   ✓ 都使用 Cross-Attention 机制融合热词信息                                │
│   ✓ 都支持热词列表的多种输入格式 (文件/URL/字符串)                          │
│                                                                              │
│ 【主要差异】                                                                 │
│                                                                              │
│ ┌────────────────────────┬──────────────────────────┬─────────────────────┐ │
│ │        特性            │   ContextualParaformer   │   SeacoParaformer   │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ 论文发表时间           │ 2023年5月                │ 2023年8月           │ │
│ │                        │ arXiv:2305.11013         │ arXiv:2308.03266    │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ LSTM 层数              │ 1 层                     │ 2 层                │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ ASF 自适应过滤         │ ✗ 不支持                 │ ✓ 支持              │ │
│ │                        │                          │ 默认保留 top-50      │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ SeACo 双重匹配         │ ✗ 不支持                 │ ✓ 支持              │ │
│ │                        │                          │ 声学层面 + 语义层面 │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ NO_BIAS 动态决策       │ ✗ 不支持                 │ ✓ 支持              │ │
│ │                        │                          │ 每个位置独立决策    │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ clas_scale 参数        │ ✓ 支持，控制热词权重     │ ✗ 不适用           │ │
│ │                        │                          │ 使用 seaco_weight   │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ 大规模热词支持         │ 一般 (全部参与计算)       │ 好 (ASF 过滤)       │ │
│ ├────────────────────────┼──────────────────────────┼─────────────────────┤ │
│ │ 热词增强精度           │ 良好                      │ 优秀                │ │
│ │                        │                          │ (ASF + SeACo +      │ │
│ │                        │                          │  NO_BIAS 三重保障)  │ │
│ └────────────────────────┴──────────────────────────┴─────────────────────┘ │
│                                                                              │
│ 【SeacoParaformer 三大创新的技术优势】                                      │
│                                                                              │
│  1. ASF (Adaptive Score Filtering)                                          │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ 问题场景: 热词列表包含 1000 个热词，当前音频只与其中 5 个相关    │    │
│     │                                                                   │    │
│     │ ContextualParaformer:                                            │    │
│     │   - 全部 1000 个热词都参与 attention 计算                        │    │
│     │   - 计算量大，且 995 个不相关热词可能产生干扰                    │    │
│     │                                                                   │    │
│     │ SeacoParaformer:                                                 │    │
│     │   - 先用 ASF 计算相关性分数，只保留最相关的 50 个               │    │
│     │   - 计算量减少，不相关热词被过滤                                 │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  2. SeACo (Semantic-Assisted Contrastive learning)                         │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ 问题场景: 热词 "邓郁松"，语音中"郁"发音接近"玉"                  │    │
│     │                                                                   │    │
│     │ 单一层面匹配:                                                     │    │
│     │   - 只看声学相似性: "郁" 和 "玉" 发音接近，可能混淆              │    │
│     │                                                                   │    │
│     │ 双重匹配:                                                         │    │
│     │   - 声学层面: "邓" 的发音之后是什么？                            │    │
│     │   - 语义层面: "邓" 作为姓氏，后面通常跟什么？                    │    │
│     │   - 热词 "邓郁松" 作为整体的语义匹配                             │    │
│     │   - 综合判断: 正确识别为 "郁"                                    │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  3. NO_BIAS 动态决策                                                        │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ 问题场景: 语句 "我认为邓郁松是对的"                               │    │
│     │         只有 "邓郁松" 是热词，其他位置不需要热词增强              │    │
│     │                                                                   │    │
│     │ ContextualParaformer:                                            │    │
│     │   - 所有位置都使用相同的热词融合                                  │    │
│     │   - clas_scale 是全局参数，无法针对每个位置调整                  │    │
│     │   - 可能在非热词位置产生副作用                                   │    │
│     │                                                                   │    │
│     │ SeacoParaformer:                                                 │    │
│     │   - 每个位置预测是否需要热词 (NO_BIAS token)                     │    │
│     │   - "我" -> 预测 NO_BIAS -> 不使用热词                          │    │
│     │   - "认" -> 预测 NO_BIAS -> 不使用热词                          │    │
│     │   - "为" -> 预测 NO_BIAS -> 不使用热词                          │    │
│     │   - "邓" -> 预测热词 -> 使用热词增强                            │    │
│     │   - "郁" -> 预测热词 -> 使用热词增强                            │    │
│     │   - "松" -> 预测热词 -> 使用热词增强                            │    │
│     │   - ...                                                          │    │
│     │   - 精细控制，避免副作用                                          │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
        """)
    
    def show_code_locations(self):
        """
        展示关键代码位置
        """
        
        print_separator("关键代码位置参考")
        
        print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                     FunASR 热词增强关键代码位置                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│ 【模型定义】                                                                 │
│                                                                              │
│  ContextualParaformer (基础热词模型):                                       │
│    模型类:   funasr/models/contextual_paraformer/model.py:40              │
│              class ContextualParaformer(Paraformer)                         │
│                                                                              │
│    解码器:   funasr/models/contextual_paraformer/decoder.py:114            │
│              class ContextualParaformerDecoder(ParaformerSANMDecoder)      │
│                                                                              │
│  SeacoParaformer (增强热词模型):                                             │
│    模型类:   funasr/models/seaco_paraformer/model.py:44                    │
│              class SeacoParaformer(BiCifParaformer, Paraformer)            │
│                                                                              │
│                                                                              │
│ 【关键函数】                                                                 │
│                                                                              │
│  1. generate_hotwords_list() - 热词列表生成                                 │
│     位置: funasr/models/contextual_paraformer/model.py:481                │
│           funasr/models/seaco_paraformer/model.py:513                     │
│                                                                              │
│     功能:                                                                    │
│     - 支持三种输入格式: 本地文件 / URL / 字符串                             │
│     - 文本 -> Token IDs 转换                                                │
│     - 添加 SOS token                                                         │
│                                                                              │
│     核心代码片段:                                                            │
│     ------------------------------------------------------------------------ │
│     def generate_hotwords_list(self, hotword_list_or_file, tokenizer=None):│
│         if hotword_list_or_file is None:                                    │
│             hotword_list = None                                              │
│         elif os.path.exists(hotword_list_or_file):  # 本地文件            │
│             with codecs.open(hotword_list_or_file, "r") as fin:           │
│                 for line in fin.readlines():                                │
│                     hw = line.strip()                                        │
│                     hotword_list.append(tokenizer.tokens2ids(hw.split()))  │
│                 hotword_list.append([self.sos])  # 添加 SOS               │
│         elif hotword_list_or_file.startswith("http"):  # URL              │
│             # 下载后处理                                                     │
│         else:  # 字符串                                                      │
│             for hw in hotword_list_or_file.strip().split():                │
│                 hotword_list.append(tokenizer.tokens2ids(hw.split()))      │
│     ------------------------------------------------------------------------ │
│                                                                              │
│                                                                              │
│  2. _hotword_representation() - 热词编码                                    │
│     位置: funasr/models/seaco_paraformer/model.py:330                     │
│                                                                              │
│     功能:                                                                    │
│     - Token IDs -> Embedding                                                │
│     - PackedSequence + LSTM 处理变长序列                                    │
│     - 取最后时间步作为热词的整体向量表示                                     │
│                                                                              │
│     核心代码片段:                                                            │
│     ------------------------------------------------------------------------ │
│     def _hotword_representation(self, hotword_pad, hotword_lengths):       │
│         # Step 1: Embedding                                                 │
│         hw_embed = self.decoder.embed(hotword_pad)                         │
│                                                                              │
│         # Step 2: PackedSequence                                            │
│         hw_embed = pack_padded_sequence(                                     │
│             hw_embed,                                                        │
│             hotword_lengths.cpu().type(torch.int64),                       │
│             batch_first=True,                                                │
│             enforce_sorted=False,                                            │
│         )                                                                    │
│                                                                              │
│         # Step 3: LSTM 编码                                                 │
│         packed_rnn_output, _ = self.bias_encoder(hw_embed)                 │
│         rnn_output, _ = pad_packed_sequence(packed_rnn_output, batch_first=True)│
│                                                                              │
│         # Step 4: 取最后有效时间步                                          │
│         _ind = np.arange(0, hw_hidden.shape[0]).tolist()                   │
│         selected = hw_hidden[_ind, [i - 1 for i in hotword_lengths]]       │
│                                                                              │
│         return selected  # 形状: (num_hotwords, hidden_dim)               │
│     ------------------------------------------------------------------------ │
│                                                                              │
│                                                                              │
│  3. _seaco_decode_with_ASF() - SeacoParaformer 解码融合                    │
│     位置: funasr/models/seaco_paraformer/model.py:234                     │
│                                                                              │
│     功能:                                                                    │
│     - ASF: 自适应过滤热词                                                   │
│     - SeACo: 双重注意力匹配                                                 │
│     - NO_BIAS: 动态决策                                                     │
│                                                                              │
│     核心代码片段:                                                            │
│     ------------------------------------------------------------------------ │
│     def _seaco_decode_with_ASF(self, ..., hw_list, nfilter=50, ...):      │
│                                                                              │
│         # ========== ASF: 自适应过滤 ==========                             │
│         if nfilter > 0 and nfilter < num_hot_word:                         │
│             # 计算相关性分数                                                 │
│             hotword_scores = self.seaco_decoder.forward_asf6(...)          │
│             hotword_scores = hotword_scores[0].sum(0).sum(0)              │
│                                                                              │
│             # 选择 top-N                                                     │
│             dec_filter = torch.topk(hotword_scores,                         │
│                                      min(nfilter, num_hot_word-1))[1].tolist()│
│                                                                              │
│             # 过滤热词表示                                                   │
│             selected = selected[add_filter]                                  │
│             # 重建 contextual_info                                           │
│                                                                              │
│         # ========== SeACo: 双重匹配 ==========                             │
│         # 层面1: CIF 注意力 (声学层面)                                      │
│         cif_attended, _ = self.seaco_decoder(contextual_info,               │
│                                                pre_acoustic_embeds)          │
│                                                                              │
│         # 层面2: Decoder 注意力 (语义层面)                                  │
│         dec_attended, _ = self.seaco_decoder(contextual_info,               │
│                                                decoder_hidden)                │
│                                                                              │
│         # 融合                                                               │
│         merged = cif_attended + dec_attended                                 │
│         dha_output = self.hotword_output_layer(merged)                      │
│         dha_pred = torch.log_softmax(dha_output, dim=-1)                    │
│                                                                              │
│         # ========== NO_BIAS: 动态决策 ==========                           │
│         def _merge_res(dec_output, dha_output):                             │
│             dha_ids = dha_output.max(-1)[-1]  # 预测 token                 │
│                                                                              │
│             # 生成 mask: 1=NO_BIAS(不需要热词), 0=需要热词                 │
│             dha_mask = (dha_ids == self.NO_BIAS).int().unsqueeze(-1)       │
│                                                                              │
│             # 计算融合系数                                                   │
│             lmbd = torch.Tensor([seaco_weight] * dha_output.shape[0])      │
│             a = (1 - lmbd) / lmbd                                           │
│             b = 1 / lmbd                                                     │
│             dha_mask = (dha_mask + a.reshape(-1, 1, 1)) / b.reshape(-1, 1, 1)│
│                                                                              │
│             # 最终融合                                                       │
│             logits = dec_output * dha_mask + dha_output * (1 - dha_mask)   │
│             return logits                                                    │
│                                                                              │
│         merged_pred = _merge_res(decoder_pred, dha_pred)                    │
│         return merged_pred                                                   │
│     ------------------------------------------------------------------------ │
│                                                                              │
│                                                                              │
│ 【配置文件】                                                                 │
│                                                                              │
│  SeacoParaformer 模板配置:                                                   │
│    位置: funasr/models/seaco_paraformer/template.yaml:18                   │
│                                                                              │
│    关键配置:                                                                 │
│      bias_encoder_type: lstm          # 热词编码器类型                      │
│      bias_encoder_bid: false          # 是否双向 LSTM                       │
│      seaco_weight: 0.01              # SeACo 损失权重                       │
│      NO_BIAS: 8377                 # NO_BIAS token ID                      │
│      inner_dim: 256                 # 隐藏层维度                            │
│                                                                              │
│                                                                              │
│ 【测试用例】                                                                 │
│                                                                              │
│  官方热词测试:                                                               │
│    位置: tests/test_asr_inference_pipeline.py:94                           │
│                                                                              │
│    测试代码:                                                                 │
│    ------------------------------------------------------------------------   │
│    def test_paraformer_large_contextual_common(self):                       │
│        param_dict = dict()                                                   │
│        param_dict["hotword"] = (                                            │
│            "https://isv-data.oss-cn-hangzhou.aliyuncs.com/..."            │
│        )                                                                     │
│        inference_pipeline = pipeline(                                        │
│            task=Tasks.auto_speech_recognition,                              │
│            model="damo/speech_paraformer-large-contextual_asr_...",       │
│            param_dict=param_dict,                                            │
│        )                                                                     │
│        rec_result = inference_pipeline(                                      │
│            audio_in="https://isv-data.oss-cn-hangzhou.aliyuncs.com/..."    │
│        )                                                                     │
│        assert rec_result["text"] == \                                       │
│            "国务院发展研究中心市场经济研究所副所长邓郁松认为"                │
│    ------------------------------------------------------------------------   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
        """)


def run_actual_test():
    """
    实际运行对比测试 (需要 FunASR 环境和本地模型)
    """
    
    print_separator("实际对比测试 (需要 FunASR 环境)")
    
    try:
        from funasr.auto.auto_model import AutoModel
        
        print("""
【注意】
实际测试需要:
1. FunASR 已正确安装
2. 模型已下载到本地 (或可通过 network 访问)
3. 测试音频文件

配置示例:
    model = AutoModel(
        model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        model_revision="v2.0.4",
        device="cpu",  # 或 "cuda"
    )
    
    # 无热词测试
    result_without = model.generate(input="test_audio.wav")
    
    # 有热词测试
    result_with = model.generate(input="test_audio.wav", hotword="hotwords.txt")

如果你想运行实际测试，请:
1. 确保模型已下载
2. 准备测试音频和热词文件
3. 修改此函数中的配置
        """)
        
    except ImportError as e:
        print(f"无法导入 FunASR: {e}")
        print("将只运行纯分析模式")


def main():
    """主函数"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                FunASR 热词增强技术深度分析 v2.0                             ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  本脚本包含:                                                                 ║
║  1. 热词处理完整技术流程分析 (基于 FunASR 源码)                             ║
║  2. 具体示例演示                                                             ║
║  3. 两代模型对比 (ContextualParaformer vs SeacoParaformer)                  ║
║  4. 关键代码位置参考                                                         ║
║  5. 实际测试入口 (需要 FunASR 环境)                                         ║
║                                                                              ║
║  运行模式:                                                                   ║
║  - 纯分析模式: 默认运行，不依赖任何外部包                                    ║
║  - 实际测试: 需要 FunASR 和模型，请修改 run_actual_test() 函数             ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════╝
    """)
    
    analyzer = HotwordTechnicalAnalyzer()
    
    # 1. 分析完整流程
    analyzer.analyze_hotword_pipeline()
    
    # 2. 示例演示
    analyzer.demonstrate_with_example()
    
    # 3. 模型对比
    analyzer.compare_architectures()
    
    # 4. 代码位置
    analyzer.show_code_locations()
    
    # 5. 尝试实际测试
    run_actual_test()
    
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                               分析完成                                       ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  【总结】                                                                    ║
║                                                                              ║
║  热词增强的核心原理:                                                         ║
║  1. 热词编码: LSTM 将热词序列编码为向量                                     ║
║  2. 注意力融合: Cross-Attention 计算热词与当前位置的相关性                  ║
║  3. 动态决策: SeacoParaformer 的 NO_BIAS 机制精细控制                      ║
║                                                                              ║
║  预期效果对比:                                                               ║
║  ┌─────────────────────────────────────────────────────────────────────┐  ║
║  │  测试音频: "国务院发展研究中心市场经济研究所副所长邓郁松认为"        │  ║
║  │                                                                      │  ║
║  │  无热词时:                                                           │  ║
║  │    可能识别为: "国务院发展研究中心市场经济研究所副所长邓玉松认为"   │  ║
║  │    错误: "郁" -> "玉" (同音字混淆)                                  │  ║
║  │                                                                      │  ║
║  │  有热词时:                                                           │  ║
║  │    正确识别为: "国务院发展研究中心市场经济研究所副所长邓郁松认为"   │  ║
║  │    原因: 热词 "邓郁松" 提升了 "郁" 的概率分数                      │  ║
║  └─────────────────────────────────────────────────────────────────────┘  ║
║                                                                              ║
║  如果你想运行实际测试:                                                       ║
║  1. 确保 FunASR 已正确安装                                                  ║
║  2. 下载模型到本地                                                          ║
║  3. 修改 run_actual_test() 函数中的配置                                    ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()
