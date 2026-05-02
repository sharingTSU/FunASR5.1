#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
热词对比测试脚本
对比同一个音频文件在有无热词时的转写结果，并展示热词处理的完整过程
"""

import os
import sys
import torch
import logging
import numpy as np
from typing import List, Dict, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

HOTWORD_TEST_AUDIO = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_hotword.wav"
HOTWORD_TEST_FILE = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/hotword.txt"

CONTEXTUAL_MODEL = "damo/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
SEACO_MODEL = "damo/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"


def print_separator(title=""):
    """打印分隔线"""
    print("\n" + "=" * 80)
    if title:
        print(f"  {title}")
        print("=" * 80)


class HotwordDebugger:
    """热词处理调试器 - 用于展示热词处理的完整过程"""
    
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.debug_info = {}
    
    def load_model(self, model_name: str, use_hotword: bool = False, hotword_file: str = None):
        """加载模型"""
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        
        print_separator(f"加载模型: {model_name}")
        
        param_dict = {}
        if use_hotword and hotword_file:
            param_dict["hotword"] = hotword_file
            logger.info(f"使用热词文件: {hotword_file}")
        
        inference_pipeline = pipeline(
            task=Tasks.auto_speech_recognition,
            model=model_name,
            param_dict=param_dict if param_dict else None,
        )
        
        self.model = inference_pipeline
        return inference_pipeline
    
    def analyze_hotword_processing(self, hotword_list: List[str], tokenizer) -> Dict[str, Any]:
        """
        分析热词处理的完整过程
        
        Args:
            hotword_list: 热词字符串列表
            tokenizer: 分词器
        
        Returns:
            包含处理过程各个阶段信息的字典
        """
        analysis = {
            "input_hotwords": hotword_list,
            "tokenization": [],
            "token_ids": [],
            "summary": {}
        }
        
        print_separator("热词处理详细过程分析")
        
        print("\n【阶段1: 输入热词列表】")
        for i, hw in enumerate(hotword_list):
            print(f"  热词[{i}]: '{hw}'")
        
        print("\n【阶段2: 分词化 (Tokenization)】")
        for i, hw in enumerate(hotword_list):
            tokens = tokenizer.tokens2ids(list(hw)) if hasattr(tokenizer, 'tokens2ids') else list(hw)
            token_ids = tokenizer.tokens2ids(list(hw)) if hasattr(tokenizer, 'tokens2ids') else []
            
            analysis["tokenization"].append({
                "hotword": hw,
                "chars": list(hw),
                "token_ids": token_ids
            })
            
            print(f"\n  热词[{i}]: '{hw}'")
            print(f"    字符序列: {list(hw)}")
            print(f"    Token IDs: {token_ids}")
            
            if hasattr(tokenizer, 'ids2tokens'):
                tokens_back = tokenizer.ids2tokens(token_ids)
                print(f"    反向映射: {tokens_back}")
        
        print("\n【阶段3: 热词编码 (Bias Encoder)】")
        print("""
  在 ContextualParaformer/SeacoParaformer 中，热词编码过程如下:
  
  1. Embedding层: 将 Token ID 映射为向量
     - 公式: hw_embed = embedding(hotword_pad)
     - 形状: (num_hotwords, max_hotword_len, embed_dim)
  
  2. LSTM编码: 使用 LSTM 编码器处理热词序列
     - 公式: packed_rnn_output, (h_n, c_n) = LSTM(hw_embed)
     - 最后时间步的隐藏状态作为热词的整体表示
  
  3. 最终热词表示:
     - 公式: selected = hw_hidden[batch_indices, hotword_lengths - 1]
     - 形状: (num_hotwords, hidden_dim)
  
  技术细节:
  - 使用 PackedSequence 处理变长热词
  - 取 LSTM 最后一个时间步的输出作为热词的整体向量表示
  - 对于 SeacoParaformer，使用 2 层双向 LSTM
        """)
        
        print("\n【阶段4: 热词融合到解码过程】")
        print("""
  ContextualParaformer 的融合方式:
  1. 将热词表示通过 cross-attention 与 decoder 输出融合
  2. 使用 clas_scale 参数控制热词权重
  3. 公式: 
     x = concat([x_src_attn, cx * clas_scale])
     x = bias_output(x) + x_self_attn
  
  SeacoParaformer 的融合方式 (更先进):
  1. ASF (Adaptive Score Filtering): 自适应过滤不相关的热词
     - 计算热词与当前解码位置的相关性分数
     - 只保留最相关的 top-N 个热词
  
  2. SeACo (Semantic-Assisted Contrastive learning): 语义辅助融合
     - cif_attended = seaco_decoder(contextual_info, pre_acoustic_embeds)
     - dec_attended = seaco_decoder(contextual_info, decoder_hidden)
     - merged = cif_attended + dec_attended
  
  3. 输出融合:
     - dha_output = hotword_output_layer(merged)
     - 使用 NO_BIAS token (通常是 8377) 标记不需要热词增强的位置
     - 动态融合公式: logits = dec_output * dha_mask + dha_output * (1 - dha_mask)
        """)
        
        return analysis
    
    def compare_results(self, result_without_hotword: Dict, result_with_hotword: Dict, 
                        expected_text: str = None) -> Dict[str, Any]:
        """
        对比有无热词时的转写结果
        
        Args:
            result_without_hotword: 无热词时的结果
            result_with_hotword: 有热词时的结果
            expected_text: 期望的正确文本
        
        Returns:
            对比分析结果
        """
        print_separator("转写结果对比分析")
        
        text_without = result_without_hotword.get('text', '') if result_without_hotword else ''
        text_with = result_with_hotword.get('text', '') if result_with_hotword else ''
        
        comparison = {
            "without_hotword": text_without,
            "with_hotword": text_with,
            "expected": expected_text,
            "changes": [],
            "analysis": ""
        }
        
        print(f"\n【无热词转写结果】: '{text_without}'")
        print(f"【有热词转写结果】: '{text_with}'")
        if expected_text:
            print(f"【期望正确结果】: '{expected_text}'")
        
        print("\n【详细差异分析】")
        
        if text_without == text_with:
            print("  结果相同，热词未产生影响")
            comparison["analysis"] = "热词未对结果产生影响"
        else:
            print("  结果不同，热词产生了影响:")
            
            min_len = min(len(text_without), len(text_with))
            changes = []
            
            for i in range(min_len):
                if text_without[i] != text_with[i]:
                    change = {
                        "position": i,
                        "without": text_without[i],
                        "with": text_with[i],
                        "context_before": text_without[max(0, i-5):i],
                        "context_after": text_without[i+1:min(len(text_without), i+6)]
                    }
                    changes.append(change)
                    print(f"    位置 {i}: '{text_without[i]}' -> '{text_with[i]}'")
            
            if len(text_without) != len(text_with):
                print(f"    长度变化: {len(text_without)} -> {len(text_with)}")
            
            comparison["changes"] = changes
            
            if expected_text:
                acc_without = self.calculate_accuracy(text_without, expected_text)
                acc_with = self.calculate_accuracy(text_with, expected_text)
                
                print(f"\n【准确率对比】")
                print(f"  无热词准确率: {acc_without:.2%}")
                print(f"  有热词准确率: {acc_with:.2%}")
                
                if acc_with > acc_without:
                    print(f"  热词提升了准确率: +{(acc_with - acc_without):.2%}")
                    comparison["analysis"] = f"热词提升准确率 +{(acc_with - acc_without):.2%}"
                else:
                    print(f"  热词降低了准确率: {(acc_with - acc_without):.2%}")
                    comparison["analysis"] = f"热词降低准确率 {(acc_with - acc_without):.2%}"
        
        return comparison
    
    def calculate_accuracy(self, predicted: str, expected: str) -> float:
        """计算字符级准确率"""
        if not predicted or not expected:
            return 0.0
        
        correct = 0
        min_len = min(len(predicted), len(expected))
        
        for i in range(min_len):
            if predicted[i] == expected[i]:
                correct += 1
        
        return correct / max(len(predicted), len(expected))


def test_with_modelscope_pipeline():
    """使用 ModelScope Pipeline 进行对比测试"""
    
    debugger = HotwordDebugger()
    
    print_separator("开始热词对比测试 - 使用 ModelScope Pipeline")
    
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    
    print("\n" + "=" * 80)
    print("  测试配置信息")
    print("=" * 80)
    print(f"  测试音频: {HOTWORD_TEST_AUDIO}")
    print(f"  热词文件: {HOTWORD_TEST_FILE}")
    print(f"  测试模型: {SEACO_MODEL}")
    print(f"  期望结果: '国务院发展研究中心市场经济研究所副所长邓郁松认为'")
    
    print("\n" + "=" * 80)
    print("  阶段1: 不使用热词进行识别")
    print("=" * 80)
    
    pipeline_without = pipeline(
        task=Tasks.auto_speech_recognition,
        model=SEACO_MODEL,
    )
    
    result_without = pipeline_without(audio_in=HOTWORD_TEST_AUDIO)
    print(f"\n  识别结果: {result_without}")
    
    print("\n" + "=" * 80)
    print("  阶段2: 使用热词进行识别")
    print("=" * 80)
    
    param_dict = {"hotword": HOTWORD_TEST_FILE}
    
    pipeline_with = pipeline(
        task=Tasks.auto_speech_recognition,
        model=SEACO_MODEL,
        param_dict=param_dict,
    )
    
    result_with = pipeline_with(audio_in=HOTWORD_TEST_AUDIO)
    print(f"\n  识别结果: {result_with}")
    
    expected_text = "国务院发展研究中心市场经济研究所副所长邓郁松认为"
    
    comparison = debugger.compare_results(
        result_without, 
        result_with, 
        expected_text
    )
    
    print("\n" + "=" * 80)
    print("  测试总结")
    print("=" * 80)
    print(f"""
  测试音频包含人名 "邓郁松" 和机构名 "国务院发展研究中心" 等专有名词。
  这些词汇在日常语言中出现频率较低，ASR模型容易识别错误。
  
  热词增强的核心原理:
  1. 热词文件包含这些专有名词
  2. 模型通过 Bias Encoder 对热词进行编码
  3. 在解码阶段，通过 Cross-Attention 机制将热词信息融合
  4. 提高热词相关字符的概率分数，从而正确识别
  
  SeacoParaformer 的优势:
  - 使用 ASF (Adaptive Score Filtering) 自适应过滤不相关热词
  - 使用 SeACo (Semantic-Assisted Contrastive learning) 更好地融合语义
  - 使用 NO_BIAS token 动态决定是否需要热词增强
    """)
    
    return comparison


def demonstrate_hotword_encoding():
    """演示热词编码过程（使用模拟数据）"""
    
    print_separator("热词编码过程演示 (模拟数据)")
    
    print("""
  假设我们有以下热词列表:
  1. "国务院发展研究中心"
  2. "市场经济研究所"
  3. "邓郁松"
  
  处理流程:
  """)
    
    print("\n  Step 1: 热词字符串 -> 字符列表 -> Token IDs")
    print("    假设词表大小为 8404，字符 '国' 对应 ID 1000，'务' 对应 ID 1001，依此类推")
    
    sample_hotwords = [
        "国务院发展研究中心",
        "市场经济研究所", 
        "邓郁松"
    ]
    
    for i, hw in enumerate(sample_hotwords):
        print(f"\n    热词[{i}]: '{hw}'")
        print(f"      字符: {list(hw)}")
        print(f"      长度: {len(hw)} 个字符")
    
    print("\n  Step 2: Token IDs -> Embedding Vectors")
    print("    公式: embed = embedding_layer(token_ids)")
    print("    形状: (num_hotwords, max_seq_len, embed_dim) = (3, 11, 256)")
    print("    说明: 256 是嵌入维度，'国务院发展研究中心' 有 11 个字符")
    
    print("\n  Step 3: Embedding -> LSTM Encoding")
    print("    公式: output, (h_n, c_n) = LSTM(packed_embedding)")
    print("    使用 PackedSequence 处理变长序列")
    print("    取最后一个时间步的隐藏状态作为热词的整体表示")
    
    print("\n  Step 4: LSTM Output -> Hotword Representation")
    print("    公式: selected = output[batch_indices, seq_lengths - 1]")
    print("    形状: (num_hotwords, hidden_dim) = (3, 256)")
    print("    每个热词被编码为一个 256 维的向量")
    
    print("\n  Step 5: Hotword Representation -> Decoder Fusion")
    print("    在解码的每个时间步:")
    print("    - 使用 Cross-Attention 计算热词与当前位置的相关性")
    print("    - 相关性高的热词会影响当前字符的预测")
    print("    - 公式: context = sum(attention_weights * hotword_embeddings)")


def main():
    """主函数"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                     热词对比测试脚本 v1.0                                    ║
╠══════════════════════════════════════════════════════════════════════════╣
║  功能:                                                                       ║
║    1. 对比同一个音频在有无热词时的转写结果                                   ║
║    2. 展示热词处理的完整技术流程                                             ║
║    3. 提供底层数据支撑的分析                                                 ║
║                                                                             ║
║  技术背景:                                                                   ║
║    - ContextualParaformer: 基础热词增强模型                                 ║
║    - SeacoParaformer: 先进热词增强模型 (ASF + SeACo)                       ║
║                                                                             ║
║  参考论文:                                                                   ║
║    - ContextualParaformer: https://arxiv.org/abs/2305.11013              ║
║    - SeACo-Paraformer: https://arxiv.org/abs/2308.03266                  ║
╚══════════════════════════════════════════════════════════════════════════╝
    """)
    
    demonstrate_hotword_encoding()
    
    try:
        comparison = test_with_modelscope_pipeline()
        return comparison
    except Exception as e:
        logger.error(f"测试执行出错: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n" + "=" * 80)
        print("  备用: 热词处理技术架构说明")
        print("=" * 80)
        
        print("""
  【热词增强 ASR 技术架构】
  
  ┌─────────────────────────────────────────────────────────────────┐
  │                         输入层                                    │
  │  音频 (WAV/PCM)    热词列表 (TXT/URL/字符串)                    │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                      特征提取层                                   │
  │  音频 -> FBank 特征 (80维 Mel 滤波器组)                          │
  │  热词 -> Token IDs (通过分词器映射)                               │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                       编码层                                      │
  │                                                                   │
  │  音频编码器 (Encoder):                                            │
  │    FBank -> Conformer -> 声学表示 (encoder_out)                  │
  │                                                                   │
  │  热词编码器 (Bias Encoder):                                       │
  │    Token IDs -> Embedding -> LSTM -> 热词表示 (contextual_info) │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                       解码层                                      │
  │                                                                   │
  │  1. Predictor (预测 token 数量)                                  │
  │     pre_acoustic_embeds, pre_token_length                       │
  │                                                                   │
  │  2. Decoder (生成 token)                                         │
  │     - 基础解码: decoder_out = decoder(encoder_out, ...)          │
  │     - 热词融合: 通过 Cross-Attention 融合 contextual_info        │
  │                                                                   │
  │  3. Seaco 特有机制:                                               │
  │     - ASF: 自适应过滤不相关热词                                   │
  │     - SeACo: 语义辅助对比学习                                     │
  │     - NO_BIAS: 动态决定是否使用热词                               │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                       输出层                                      │
  │  Token IDs -> 字符 -> 后处理 -> 最终文本                          │
  └─────────────────────────────────────────────────────────────────┘


  【关键技术点详解】
  
  1. Bias Encoder (热词编码器):
     - 本质是一个 LSTM 网络
     - 输入: 热词的 token embedding 序列
     - 输出: 热词的整体向量表示 (LSTM 最后一个时间步的隐藏状态)
     - 作用: 将离散的热词转换为连续的向量表示
  
  2. Cross-Attention (交叉注意力):
     - 在解码的每个时间步，计算解码器状态与热词表示的注意力权重
     - 权重高的热词会对当前预测产生更大影响
     - 公式: attention = softmax(Q*K^T / sqrt(d_k)) * V
  
  3. ASF (Adaptive Score Filtering):
     - SeacoParaformer 新增机制
     - 预先计算所有热词与音频的相关性分数
     - 只保留相关性最高的 top-N 个热词
     - 减少计算量，避免不相关热词的干扰
  
  4. NO_BIAS Token:
     - 特殊 token (ID=8377)
     - 表示当前位置不需要热词增强
     - 模型会动态学习何时使用热词，何时不使用
     - 实现更精细的控制
  
  5. 输出融合:
     - 基础输出: decoder_pred = log_softmax(decoder_out)
     - 热词输出: dha_pred = log_softmax(hotword_output_layer(merged))
     - 融合: logits = decoder_pred * dha_mask + dha_pred * (1 - dha_mask)
     - 其中 dha_mask 由 NO_BIAS token 的预测决定
        """)
        
        return None


if __name__ == "__main__":
    main()
