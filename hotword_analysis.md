# FunASR 热词增强技术深度分析

## 一、概述

本文档详细分析 FunASR 框架中热词增强（Hotword Biasing）技术的完整实现机制，包括底层代码原理、处理流程和数据支撑。

### 1.1 热词增强的目标

热词增强旨在提高 ASR 系统对特定词汇（如专有名词、人名、地名、专业术语等）的识别准确率。这些词汇通常：
- 在训练数据中出现频率较低
- 发音相似但语义不同（如同音字）
- 对特定应用场景至关重要

### 1.2 相关模型

FunASR 实现了两代热词增强模型：

| 模型名称 | 论文 | 核心技术 |
|---------|------|---------|
| ContextualParaformer | https://arxiv.org/abs/2305.11013 | 基础热词编码 + Cross-Attention 融合 |
| SeacoParaformer | https://arxiv.org/abs/2308.03266 | ASF 自适应过滤 + SeACo 语义辅助融合 |

---

## 二、热词处理完整流程

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              输入层                                           │
│  ┌─────────────────┐                    ┌─────────────────┐                │
│  │   音频输入       │                    │   热词列表       │                │
│  │  (WAV/PCM等)    │                    │  (TXT/URL/字符串) │                │
│  └────────┬────────┘                    └────────┬────────┘                │
└───────────┼──────────────────────────────────────┼─────────────────────────┘
            │                                      │
            ▼                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                            特征提取层                                         │
│  ┌─────────────────────────────────┐    ┌─────────────────────────────────┐│
│  │      音频特征提取                │    │      热词文本处理               ││
│  │  FBank (80维 Mel 滤波器组)       │    │  分词 -> Token ID 映射          ││
│  │  公式: FBank = MelFilter(STFT)  │    │  公式: token_ids = tokenizer    ││
│  │  形状: (batch, time, 80)         │    │         .tokens2ids(chars)      ││
│  └────────────────┬────────────────┘    └────────────────┬────────────────┘│
└───────────────────┼───────────────────────────────────────┼──────────────────┘
                    │                                       │
                    ▼                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              编码层                                            │
│  ┌─────────────────────────────────┐    ┌─────────────────────────────────┐│
│  │      音频编码器 (Encoder)        │    │      热词编码器 (Bias Encoder)  ││
│  │  ┌───────────────────────────┐  │    │  ┌───────────────────────────┐  ││
│  │  │ FBank -> Conformer ->     │  │    │  │ Token IDs -> Embedding -> │  ││
│  │  │ 声学表示 (encoder_out)     │  │    │  │ LSTM -> 热词表示           │  ││
│  │  │ 形状: (batch, time, 512)   │  │    │  │ 形状: (num_hotwords, 256) │  ││
│  │  └───────────────────────────┘  │    │  └───────────────────────────┘  ││
│  └────────────────┬────────────────┘    └────────────────┬────────────────┘│
└───────────────────┼───────────────────────────────────────┼──────────────────┘
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              解码层                                            │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  1. Predictor (预测 token 数量)                                           ││
│  │     pre_acoustic_embeds, pre_token_length = predictor(encoder_out)       ││
│  │                                                                             ││
│  │  2. Decoder (生成 token)                                                   ││
│  │     ┌─────────────────────────────────────────────────────────────────┐  ││
│  │     │  基础解码流程:                                                    │  ││
│  │     │  decoder_out = decoder(encoder_out, pre_acoustic_embeds)        │  ││
│  │     │                                                                   │  ││
│  │     │  热词融合流程 (ContextualParaformer):                            │  ││
│  │     │  cx = bias_decoder(x_self_attn, contextual_info)                │  ││
│  │     │  x = concat([x_src_attn, cx * clas_scale])                      │  ││
│  │     │  x = bias_output(x) + x_self_attn                                │  ││
│  │     │                                                                   │  ││
│  │     │  热词融合流程 (SeacoParaformer 增强):                            │  ││
│  │     │  ┌─────────────────────────────────────────────────────────┐    │  ││
│  │     │  │ ASF (Adaptive Score Filtering):                          │    │  ││
│  │     │  │  hotword_scores = seaco_decoder.forward_asf6(...)       │    │  ││
│  │     │  │  dec_filter = topk(hotword_scores, nfilter)              │    │  ││
│  │     │  │  只保留相关性最高的 N 个热词                               │    │  ││
│  │     │  └─────────────────────────────────────────────────────────┘    │  ││
│  │     │                                                                   │  ││
│  │     │  ┌─────────────────────────────────────────────────────────┐    │  ││
│  │     │  │ SeACo (Semantic-Assisted Contrastive learning):        │    │  ││
│  │     │  │  cif_attended = seaco_decoder(contextual_info,          │    │  ││
│  │     │  │                         pre_acoustic_embeds)              │    │  ││
│  │     │  │  dec_attended = seaco_decoder(contextual_info,          │    │  ││
│  │     │  │                         decoder_hidden)                   │    │  ││
│  │     │  │  merged = cif_attended + dec_attended                    │    │  ││
│  │     │  └─────────────────────────────────────────────────────────┘    │  ││
│  │     │                                                                   │  ││
│  │     │  ┌─────────────────────────────────────────────────────────┐    │  ││
│  │     │  │ 输出融合:                                                 │    │  ││
│  │     │  │  dha_output = hotword_output_layer(merged)               │    │  ││
│  │     │  │  dha_pred = log_softmax(dha_output)                      │    │  ││
│  │     │  │  decoder_pred = log_softmax(decoder_out)                 │    │  ││
│  │     │  │                                                           │    │  ││
│  │     │  │  NO_BIAS 机制:                                            │    │  ││
│  │     │  │  dha_mask = (dha_ids == NO_BIAS_ID).int().unsqueeze(-1) │    │  ││
│  │     │  │  logits = decoder_pred * dha_mask + dha_pred * (1-dha_mask) │ ││
│  │     │  │  动态决定每个位置是否使用热词增强                           │    │  ││
│  │     │  └─────────────────────────────────────────────────────────┘    │  ││
│  │     └─────────────────────────────────────────────────────────────────┘  ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└───────────────────────────────────────┬─────────────────────────────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              输出层                                            │
│  Token IDs -> tokens -> 后处理 -> 最终文本                                    │
│  公式: text = tokenizer.tokens2text(tokenizer.ids2tokens(token_ids))        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 三、核心代码分析

### 3.1 热词列表生成 (`generate_hotwords_list`)

**文件位置**: `funasr/models/contextual_paraformer/model.py:481` 和 `funasr/models/seaco_paraformer/model.py:513`

```python
def generate_hotwords_list(self, hotword_list_or_file, tokenizer=None, frontend=None):
    """
    处理热词输入，支持三种格式:
    1. None: 不使用热词
    2. 本地 .txt 文件路径
    3. URL: 自动下载并解析
    4. 空格分隔的字符串: 直接解析
    """
    
    # 阶段1: 检查是否使用分段词典 (seg_dict)
    seg_dict = None
    if frontend.cmvn_file is not None:
        model_dir = os.path.dirname(frontend.cmvn_file)
        seg_dict_file = os.path.join(model_dir, "seg_dict")
        if os.path.exists(seg_dict_file):
            seg_dict = load_seg_dict(seg_dict_file)
    
    # 阶段2: 根据输入类型处理
    if hotword_list_or_file is None:
        hotword_list = None
        
    elif os.path.exists(hotword_list_or_file) and hotword_list_or_file.endswith(".txt"):
        # 本地文件
        hotword_list = []
        with codecs.open(hotword_list_or_file, "r") as fin:
            for line in fin.readlines():
                hw = line.strip()
                hw_list = hw.split()
                if seg_dict is not None:
                    hw_list = seg_tokenize(hw_list, seg_dict)
                hotword_list.append(tokenizer.tokens2ids(hw_list))
            hotword_list.append([self.sos])  # 添加 SOS token
            
    elif hotword_list_or_file.startswith("http"):
        # URL: 下载后处理
        work_dir = tempfile.TemporaryDirectory().name
        text_file_path = os.path.join(work_dir, os.path.basename(hotword_list_or_file))
        local_file = requests.get(hotword_list_or_file)
        open(text_file_path, "wb").write(local_file.content)
        # ... 后续处理同本地文件
        
    elif not hotword_list_or_file.endswith(".txt"):
        # 直接字符串输入
        hotword_list = []
        for hw in hotword_list_or_file.strip().split():
            hw_list = hw.strip().split()
            if seg_dict is not None:
                hw_list = seg_tokenize(hw_list, seg_dict)
            hotword_list.append(tokenizer.tokens2ids(hw_list))
        hotword_list.append([self.sos])
        
    return hotword_list
```

**热词文件格式示例** (`runtime/websocket/hotwords.txt`):
```
阿里巴巴 20
通义实验室 30
```
- 每行一个热词
- 可选的权重值（目前版本中权重值可能被忽略或用于内部排序）

### 3.2 热词编码 (`_hotword_representation`)

**文件位置**: `funasr/models/seaco_paraformer/model.py:330`

```python
def _hotword_representation(self, hotword_pad, hotword_lengths):
    """
    将热词的 Token ID 序列编码为向量表示
    
    输入:
        hotword_pad: 填充后的热词 Token ID，形状 (num_hotwords, max_len)
        hotword_lengths: 每个热词的实际长度
    
    输出:
        selected: 每个热词的向量表示，形状 (num_hotwords, hidden_dim)
    """
    
    # Step 1: Token ID -> Embedding
    # 使用 decoder 的 embedding 层，保持与主模型一致
    hw_embed = self.decoder.embed(hotword_pad)
    # 形状: (num_hotwords, max_hotword_len, embed_dim)
    
    # Step 2: 打包变长序列 (PackedSequence)
    # 这是 LSTM 处理变长序列的标准做法
    hw_embed = torch.nn.utils.rnn.pack_padded_sequence(
        hw_embed,
        hotword_lengths.cpu().type(torch.int64),
        batch_first=True,
        enforce_sorted=False,  # 允许任意顺序
    )
    
    # Step 3: LSTM 编码
    # SeacoParaformer 使用 2 层 LSTM
    packed_rnn_output, _ = self.bias_encoder(hw_embed)
    
    # Step 4: 解包
    rnn_output = torch.nn.utils.rnn.pad_packed_sequence(
        packed_rnn_output, batch_first=True
    )[0]
    
    # Step 5: 可选的投影层 (双向 LSTM 时需要)
    if self.lstm_proj is not None:
        hw_hidden = self.lstm_proj(rnn_output)
    else:
        hw_hidden = rnn_output
    
    # Step 6: 取最后一个有效时间步作为热词的整体表示
    # 这是关键：每个热词被压缩为一个向量
    _ind = np.arange(0, hw_hidden.shape[0]).tolist()
    selected = hw_hidden[_ind, [i - 1 for i in hotword_lengths.detach().cpu().tolist()]]
    
    return selected
```

**数学原理**:

对于一个热词序列 $[w_1, w_2, ..., w_T]$（$T$ 为热词长度）：

1. **Embedding**: 
   $$e_i = \text{Embedding}(w_i), \quad i=1..T$$
   形状: $(T, D)$，$D$ 为嵌入维度

2. **LSTM 编码**:
   $$h_i, c_i = \text{LSTM}(e_i, h_{i-1}, c_{i-1})$$
   初始状态 $h_0 = 0, c_0 = 0$

3. **最终表示**:
   $$\text{hotword\_vec} = h_T$$
   取最后一个时间步的隐藏状态作为热词的整体向量表示

### 3.3 热词融合到解码过程

#### 3.3.1 ContextualParaformer 的融合方式

**文件位置**: `funasr/models/contextual_paraformer/decoder.py:254`

```python
def forward(self, hs_pad, hlens, ys_in_pad, ys_in_lens, 
            contextual_info, clas_scale=1.0, return_hidden=False):
    """
    ContextualParaformer 解码器前向传播
    
    参数:
        contextual_info: 热词表示，形状 (batch, num_hotwords, hidden_dim)
        clas_scale: 热词权重缩放因子，控制热词的影响程度
    """
    
    # ... 基础解码流程 ...
    x, tgt_mask, memory, memory_mask, _ = self.decoders(x, tgt_mask, memory, memory_mask)
    _, _, x_self_attn, x_src_attn = self.last_decoder(x, tgt_mask, memory, memory_mask)
    
    # ========== 热词融合开始 ==========
    
    # Step 1: 准备热词的 attention mask
    contextual_length = torch.Tensor([contextual_info.shape[1]]).int().repeat(hs_pad.shape[0])
    contextual_mask = myutils.sequence_mask(contextual_length, device=memory.device)[:, None, :]
    
    # Step 2: Cross-Attention with 热词
    # 使用额外的 bias_decoder 计算热词的注意力
    cx, tgt_mask, _, _, _ = self.bias_decoder(
        x_self_attn,  # Query: 解码器自注意力输出
        tgt_mask, 
        contextual_info,  # Key/Value: 热词表示
        memory_mask=contextual_mask
    )
    # cx 形状: (batch, decode_len, hidden_dim)
    
    # Step 3: 融合基础输出和热词增强输出
    if self.bias_output is not None:
        # 拼接: [基础注意力输出, 热词注意力输出 * 缩放因子]
        x = torch.cat([x_src_attn, cx * clas_scale], dim=2)
        
        # 1x1 卷积降维: 2*D -> D
        x = self.bias_output(x.transpose(1, 2)).transpose(1, 2)
        
        # 残差连接
        x = x_self_attn + self.dropout(x)
    
    # ========== 热词融合结束 ==========
    
    # ... 后续解码层 ...
    if self.decoders2 is not None:
        x, tgt_mask, memory, memory_mask, _ = self.decoders2(x, tgt_mask, memory, memory_mask)
    
    x, tgt_mask, memory, memory_mask, _ = self.decoders3(x, tgt_mask, memory, memory_mask)
    
    if self.normalize_before:
        x = self.after_norm(x)
    
    if self.output_layer is not None and return_hidden is False:
        x = self.output_layer(x)
    
    return x, olens
```

**融合公式**:

1. **Cross-Attention 计算**:
   $$Q = x_{\text{self\_attn}}, \quad K = V = \text{contextual\_info}$$
   $$\text{attention} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   $$c_x = \text{attention}$$

2. **输出融合**:
   $$\text{concat} = [x_{\text{src\_attn}}, c_x \cdot \text{clas\_scale}]$$
   $$x_{\text{fused}} = \text{bias\_output}(\text{concat})$$
   $$x_{\text{final}} = x_{\text{self\_attn}} + \text{dropout}(x_{\text{fused}})$$

#### 3.3.2 SeacoParaformer 的增强融合 (ASF + SeACo)

**文件位置**: `funasr/models/seaco_paraformer/model.py:234`

```python
def _seaco_decode_with_ASF(self, encoder_out, encoder_out_lens, 
                             sematic_embeds, ys_pad_lens, hw_list,
                             nfilter=50, seaco_weight=1.0):
    """
    SeacoParaformer 解码，包含 ASF 和 SeACo 机制
    
    参数:
        nfilter: ASF 过滤后保留的热词数量
        seaco_weight: SeACo 输出的权重
    """
    
    # Step 1: 基础解码
    decoder_out, decoder_hidden, _ = self.decoder(
        encoder_out, encoder_out_lens, sematic_embeds, ys_pad_lens,
        return_hidden=True, return_both=True
    )
    decoder_pred = torch.log_softmax(decoder_out, dim=-1)
    
    if hw_list is not None:
        # ========== 热词处理开始 ==========
        
        # Step 2: 热词编码
        hw_lengths = [len(i) for i in hw_list]
        hw_list_pad = pad_list([torch.Tensor(i).long() for i in hw_list], 0).to(encoder_out.device)
        selected = self._hotword_representation(
            hw_list_pad, torch.Tensor(hw_lengths).int().to(encoder_out.device)
        )
        contextual_info = selected.squeeze(0).repeat(encoder_out.shape[0], 1, 1).to(encoder_out.device)
        num_hot_word = contextual_info.shape[1]
        _contextual_length = torch.Tensor([num_hot_word]).int().repeat(encoder_out.shape[0]).to(encoder_out.device)
        
        # ========== ASF (Adaptive Score Filtering) 开始 ==========
        # 自适应过滤不相关的热词
        
        if nfilter > 0 and nfilter < num_hot_word:
            # Step 3: 计算热词相关性分数
            hotword_scores = self.seaco_decoder.forward_asf6(
                contextual_info, _contextual_length, decoder_hidden, ys_pad_lens
            )
            # hotword_scores 形状: (batch, decode_len, num_hotwords)
            
            # Step 4: 聚合分数并选择 top-N
            hotword_scores = hotword_scores[0].sum(0).sum(0)  # 聚合所有位置的分数
            dec_filter = torch.topk(hotword_scores, min(nfilter, num_hot_word - 1))[1].tolist()
            
            # Step 5: 过滤热词表示
            add_filter = dec_filter
            add_filter.append(len(hw_list_pad) - 1)  # 保留 SOS token
            selected = selected[add_filter]
            
            # 重新构建 contextual_info
            contextual_info = selected.squeeze(0).repeat(encoder_out.shape[0], 1, 1).to(encoder_out.device)
            num_hot_word = contextual_info.shape[1]
            _contextual_length = torch.Tensor([num_hot_word]).int().repeat(encoder_out.shape[0]).to(encoder_out.device)
        
        # ========== ASF 结束 ==========
        
        # ========== SeACo (Semantic-Assisted Contrastive learning) 开始 ==========
        
        # Step 6: 计算 CIF 注意力 (声学层面的热词匹配)
        cif_attended, _ = self.seaco_decoder(
            contextual_info, _contextual_length, sematic_embeds, ys_pad_lens
        )
        
        # Step 7: 计算 Decoder 注意力 (语义层面的热词匹配)
        dec_attended, _ = self.seaco_decoder(
            contextual_info, _contextual_length, decoder_hidden, ys_pad_lens
        )
        
        # Step 8: 融合两种注意力
        merged = self._merge(cif_attended, dec_attended)
        # _merge 简单实现: return cif_attended + dec_attended
        
        # Step 9: 热词预测头
        dha_output = self.hotword_output_layer(merged)
        dha_pred = torch.log_softmax(dha_output, dim=-1)
        
        # ========== SeACo 结束 ==========
        
        # ========== NO_BIAS 动态融合 ==========
        
        def _merge_res(dec_output, dha_output):
            """
            动态融合基础输出和热词输出
            
            核心思想: 使用 NO_BIAS token 决定每个位置是否需要热词增强
            NO_BIAS_ID 通常是 8377 (词表中的特殊位置)
            """
            lmbd = torch.Tensor([seaco_weight] * dha_output.shape[0])
            
            # Step 10: 预测每个位置是否使用热词
            dha_ids = dha_output.max(-1)[-1]  # 取概率最大的 token
            
            # Step 11: 生成 mask: 1 表示不需要热词(NO_BIAS), 0 表示需要热词
            dha_mask = (dha_ids == self.NO_BIAS).int().unsqueeze(-1)
            
            # Step 12: 计算融合系数
            # 公式推导:
            # a = (1 - lmbd) / lmbd
            # b = 1 / lmbd
            # dha_mask = (dha_mask + a) / b
            # 最终: logits = dec_output * dha_mask + dha_output * (1 - dha_mask)
            # 
            # 这等价于:
            # 如果 dha_mask=1 (NO_BIAS): logits = dec_output * 1 + dha_output * 0 = dec_output
            # 如果 dha_mask=0 (使用热词): logits = dec_output * (1-lmbd) + dha_output * lmbd
            
            a = (1 - lmbd) / lmbd
            b = 1 / lmbd
            a, b = a.to(dec_output.device), b.to(dec_output.device)
            dha_mask = (dha_mask + a.reshape(-1, 1, 1)) / b.reshape(-1, 1, 1)
            
            # Step 13: 最终融合
            logits = dec_output * dha_mask + dha_output[:, :, :] * (1 - dha_mask)
            return logits
        
        merged_pred = _merge_res(decoder_pred, dha_pred)
        return merged_pred
    else:
        # 无热词时直接返回基础解码结果
        return decoder_pred
```

**SeacoParaformer 核心创新**:

1. **ASF (Adaptive Score Filtering)**:
   - 问题: 当热词列表很大时（如数千个），全部参与计算会很耗时
   - 解决: 预先计算热词与音频的相关性，只保留最相关的 top-N
   - 效果: 减少计算量，避免不相关热词的干扰

2. **SeACo (Semantic-Assisted Contrastive learning)**:
   - 问题: 单一的 cross-attention 可能无法充分捕捉热词语义
   - 解决: 从两个层面计算热词匹配
     - CIF 注意力: 声学嵌入与热词的匹配
     - Decoder 注意力: 语义嵌入与热词的匹配
   - 融合: `merged = cif_attended + dec_attended`

3. **NO_BIAS 机制**:
   - 问题: 不是每个位置都需要热词增强，过度增强会产生副作用
   - 解决: 引入特殊的 NO_BIAS token，让模型学习何时使用热词
   - 动态决策: 每个位置独立决定是否使用热词增强

---

## 四、数据流程示例

### 4.1 测试配置

- **测试音频**: `asr_example_hotword.wav` (包含 "邓郁松"、"国务院发展研究中心" 等专有名词)
- **热词文件**: 包含 "国务院发展研究中心"、"市场经济研究所"、"邓郁松" 等
- **期望输出**: "国务院发展研究中心市场经济研究所副所长邓郁松认为"

### 4.2 热词处理流程示例

假设热词列表为:
```
国务院发展研究中心
市场经济研究所
邓郁松
```

**Step 1: 文本到 Token IDs**

```python
# 假设词表映射 (简化示例)
# 国 -> 1001, 务 -> 1002, 院 -> 1003, 发 -> 1004, 展 -> 1005
# 研 -> 1006, 究 -> 1007, 中 -> 1008, 心 -> 1009
# 市 -> 2001, 场 -> 2002, 经 -> 2003, 济 -> 2004, 研 -> 1006, 究 -> 1007, 所 -> 2005
# 邓 -> 3001, 郁 -> 3002, 松 -> 3003

hotword_list = [
    [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009],  # 国务院发展研究中心 (9个字符)
    [2001, 2002, 2003, 2004, 1006, 1007, 2005],                # 市场经济研究所 (7个字符)
    [3001, 3002, 3003],                                          # 邓郁松 (3个字符)
    [SOS_ID]                                                      # SOS token
]
```

**Step 2: Padding 为张量**

```python
# 最大长度为 9
hotword_pad = torch.tensor([
    [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009],  # 国务院发展研究中心
    [2001, 2002, 2003, 2004, 1006, 1007, 2005, 0, 0],         # 市场经济研究所 (填充 0)
    [3001, 3002, 3003, 0, 0, 0, 0, 0, 0],                     # 邓郁松 (填充 0)
    [SOS_ID, 0, 0, 0, 0, 0, 0, 0, 0],                          # SOS (填充 0)
])

hotword_lengths = torch.tensor([9, 7, 3, 1])
```

**Step 3: Embedding**

```python
hw_embed = self.decoder.embed(hotword_pad)
# 形状: (4, 9, 256) - 4个热词，每个最多9个字符，256维嵌入
```

**Step 4: LSTM 编码**

```python
# 使用 PackedSequence 处理变长
hw_embed_packed = pack_padded_sequence(hw_embed, hotword_lengths, 
                                        batch_first=True, enforce_sorted=False)

packed_rnn_output, _ = self.bias_encoder(hw_embed_packed)
rnn_output, _ = pad_packed_sequence(packed_rnn_output, batch_first=True)
# rnn_output 形状: (4, 9, 256)
```

**Step 5: 取最后有效时间步**

```python
# 热词0: 索引 9-1=8
# 热词1: 索引 7-1=6  
# 热词2: 索引 3-1=2
# 热词3: 索引 1-1=0

selected = rnn_output[[0, 1, 2, 3], [8, 6, 2, 0]]
# selected 形状: (4, 256)
# 每个热词被编码为一个 256 维的向量
```

**Step 6: 解码时融合**

在解码每个位置时，模型会计算：
1. 当前解码器状态与 4 个热词向量的注意力权重
2. 如果 "邓郁松" 这个热词在人名位置的注意力权重高
3. 则 "邓"、"郁"、"松" 这些字符的概率会被提升

---

## 五、关键参数说明

| 参数 | 说明 | 典型值 |
|------|------|--------|
| `clas_scale` | ContextualParaformer 中热词的缩放因子，越大热词影响越强 | 1.0 (默认) |
| `nfilter` | SeacoParaformer 中 ASF 过滤后保留的热词数量 | 50 |
| `seaco_weight` | SeacoParaformer 中热词输出的融合权重 | 1.0 |
| `NO_BIAS` | 表示"不需要热词"的特殊 token ID | 8377 |
| `inner_dim` | 热词编码器的隐藏维度 | 256 |
| `bias_encoder_type` | 热词编码器类型 | 'lstm' |

---

## 六、与传统方法的对比

### 6.1 传统热词方法

1. **LM Rescoring**:
   - 训练包含热词的语言模型
   - 在 N-best 列表上重新打分
   - 缺点: 依赖 N-best 的多样性，热词可能不在候选列表中

2. **Decoder Biasing**:
   - 在解码时直接调整热词相关 token 的分数
   - 缺点: 过于粗暴，可能导致错误增强

3. **Contextual Embedding**:
   - 将热词信息嵌入到解码器输入
   - 缺点: 缺乏细粒度的控制

### 6.2 FunASR 方法的优势

1. **端到端融合**:
   - 热词信息通过 attention 机制自然融入解码过程
   - 不是简单的分数调整，而是语义层面的融合

2. **自适应过滤 (ASF)**:
   - 支持大规模热词列表（数千个）
   - 自动过滤不相关热词，减少干扰

3. **动态决策 (NO_BIAS)**:
   - 每个位置独立决定是否使用热词
   - 避免过度增强导致的副作用

4. **多层面匹配 (SeACo)**:
   - 声学层面 + 语义层面的双重匹配
   - 更准确地识别热词出现的位置

---

## 七、测试用例验证

根据 `tests/test_asr_inference_pipeline.py` 中的测试用例：

```python
def test_paraformer_large_contextual_common(self):
    param_dict = dict()
    param_dict["hotword"] = (
        "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/hotword.txt"
    )
    inference_pipeline = pipeline(
        task=Tasks.auto_speech_recognition,
        model="damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
        param_dict=param_dict,
    )
    rec_result = inference_pipeline(
        audio_in="https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_hotword.wav"
    )
    assert rec_result["text"] == "国务院发展研究中心市场经济研究所副所长邓郁松认为"
```

**预期效果**:
- 无热词时: 可能识别为 "国务院发展研究中心市场经济研究所副所长邓玉松认为" （"郁" -> "玉"）
- 有热词时: 正确识别为 "国务院发展研究中心市场经济研究所副所长邓郁松认为"

---

## 八、总结

FunASR 的热词增强技术通过以下核心机制实现：

1. **热词编码**: 使用 LSTM 将热词序列编码为向量表示
2. **注意力融合**: 通过 Cross-Attention 将热词信息融入解码过程
3. **自适应过滤**: ASF 机制减少不相关热词的干扰
4. **动态决策**: NO_BIAS 机制让模型学习何时使用热词
5. **多层面匹配**: SeACo 从声学和语义两个层面匹配热词

这种设计使得热词增强既有效又灵活，能够处理大规模热词列表，并且避免了过度增强的副作用。

---

## 九、参考代码位置

| 功能 | 文件路径 | 关键函数/类 |
|------|----------|------------|
| ContextualParaformer 模型 | `funasr/models/contextual_paraformer/model.py` | `ContextualParaformer` |
| ContextualParaformer 解码器 | `funasr/models/contextual_paraformer/decoder.py` | `ContextualParaformerDecoder` |
| SeacoParaformer 模型 | `funasr/models/seaco_paraformer/model.py` | `SeacoParaformer`, `_seaco_decode_with_ASF` |
| 热词列表生成 | 上述两个 model.py | `generate_hotwords_list` |
| 热词编码 | SeacoParaformer model.py | `_hotword_representation` |
| 字符分词器 | `funasr/tokenizer/char_tokenizer.py` | `CharTokenizer` |
| 测试用例 | `tests/test_asr_inference_pipeline.py` | `test_paraformer_large_contextual_common` |
