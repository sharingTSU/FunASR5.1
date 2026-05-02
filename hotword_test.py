#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
FunASR 热词增强对比测试脚本
使用 FunASR 原生 API，不依赖外部包

运行方式:
    python hotword_test.py
    或
    python hotword_test.py --help
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List, Optional, Any

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


TEST_CONFIG = {
    "default_model": "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    
    "test_cases": [
        {
            "name": "官方测试用例",
            "audio_url": "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_hotword.wav",
            "hotword_url": "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/hotword.txt",
            "expected_text": "国务院发展研究中心市场经济研究所副所长邓郁松认为",
            "description": "包含人名 '邓郁松' 和机构名 '国务院发展研究中心' 等专有名词",
        }
    ],
    
    "sample_hotwords": [
        "国务院发展研究中心",
        "市场经济研究所",
        "邓郁松",
    ]
}


def print_separator(title: str = "", width: int = 80):
    """打印分隔线"""
    print("\n" + "=" * width)
    if title:
        print(f"  {title}")
        print("=" * width)


class HotwordTestResult:
    """热词测试结果类"""
    
    def __init__(self):
        self.without_hotword: Dict[str, Any] = {}
        self.with_hotword: Dict[str, Any] = {}
        self.expected_text: str = ""
        self.analysis: Dict[str, Any] = {}
    
    def compare(self) -> Dict[str, Any]:
        """对比有无热词的结果"""
        
        text_without = self.without_hotword.get('text', '') if self.without_hotword else ''
        text_with = self.with_hotword.get('text', '') if self.with_hotword else ''
        
        comparison = {
            "text_without": text_without,
            "text_with": text_with,
            "expected": self.expected_text,
            "changed": text_without != text_with,
            "differences": [],
            "accuracy_without": 0.0,
            "accuracy_with": 0.0,
            "improvement": 0.0
        }
        
        if text_without and text_with:
            min_len = min(len(text_without), len(text_with))
            for i in range(min_len):
                if text_without[i] != text_with[i]:
                    comparison["differences"].append({
                        "position": i,
                        "without": text_without[i],
                        "with": text_with[i],
                        "context_before": text_without[max(0, i-5):i],
                        "context_after": text_without[i+1:min(len(text_without), i+6)]
                    })
            
            if len(text_without) != len(text_with):
                comparison["length_difference"] = {
                    "without": len(text_without),
                    "with": len(text_with)
                }
        
        if self.expected_text:
            comparison["accuracy_without"] = self._calculate_accuracy(text_without, self.expected_text)
            comparison["accuracy_with"] = self._calculate_accuracy(text_with, self.expected_text)
            comparison["improvement"] = comparison["accuracy_with"] - comparison["accuracy_without"]
        
        return comparison
    
    def _calculate_accuracy(self, predicted: str, expected: str) -> float:
        """计算字符级准确率"""
        if not predicted or not expected:
            return 0.0
        
        correct = 0
        min_len = min(len(predicted), len(expected))
        
        for i in range(min_len):
            if predicted[i] == expected[i]:
                correct += 1
        
        return correct / max(len(predicted), len(expected))


class HotwordTestRunner:
    """热词测试运行器"""
    
    def __init__(self, args):
        self.args = args
        self.model = None
        self.debug_info = {}
    
    def check_funasr_available(self) -> bool:
        """检查 FunASR 是否可用"""
        try:
            import funasr
            logger.info(f"FunASR 版本: {funasr.__version__ if hasattr(funasr, '__version__') else 'unknown'}")
            return True
        except ImportError as e:
            logger.error(f"FunASR 未安装: {e}")
            return False
    
    def load_model(self, model_name: str = None):
        """加载模型"""
        if not self.check_funasr_available():
            return None
        
        from funasr.auto.auto_model import AutoModel
        
        model_name = model_name or self.args.model or TEST_CONFIG["default_model"]
        
        print_separator(f"加载模型: {model_name}")
        
        try:
            model_kwargs = {
                "model": model_name,
                "model_revision": self.args.model_revision or "v2.0.4",
                "device": self.args.device or "cpu",
                "disable_pbar": self.args.disable_pbar,
            }
            
            if self.args.local_model:
                model_kwargs["model"] = self.args.local_model
                logger.info(f"使用本地模型: {self.args.local_model}")
            
            logger.info(f"模型参数: {model_kwargs}")
            
            self.model = AutoModel(**model_kwargs)
            logger.info("模型加载成功")
            return self.model
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run_single_test(self, test_case: Dict) -> Optional[HotwordTestResult]:
        """运行单个测试用例"""
        
        if self.model is None:
            logger.error("模型未加载，无法运行测试")
            return None
        
        result = HotwordTestResult()
        result.expected_text = test_case.get("expected_text", "")
        
        print_separator(f"测试用例: {test_case.get('name', '未命名')}")
        print(f"  描述: {test_case.get('description', '无描述')}")
        
        audio_input = test_case.get("audio_url") or self.args.audio
        if not audio_input:
            logger.error("未提供音频输入")
            return None
        
        print(f"  音频输入: {audio_input}")
        
        try:
            print_separator("测试1: 不使用热词")
            result.without_hotword = self._run_inference(audio_input, hotword=None)
            print(f"  识别结果: {result.without_hotword}")
            
        except Exception as e:
            logger.error(f"无热词测试失败: {e}")
            import traceback
            traceback.print_exc()
        
        try:
            hotword_input = test_case.get("hotword_url") or self.args.hotword
            if hotword_input:
                print_separator("测试2: 使用热词")
                print(f"  热词输入: {hotword_input}")
                result.with_hotword = self._run_inference(audio_input, hotword=hotword_input)
                print(f"  识别结果: {result.with_hotword}")
            
        except Exception as e:
            logger.error(f"有热词测试失败: {e}")
            import traceback
            traceback.print_exc()
        
        return result
    
    def _run_inference(self, audio_input: str, hotword: str = None) -> Dict:
        """运行推理"""
        if self.model is None:
            return {}
        
        inference_kwargs = {}
        if hotword:
            inference_kwargs["hotword"] = hotword
            logger.info(f"使用热词参数: {hotword}")
        
        results = self.model.generate(input=audio_input, **inference_kwargs)
        
        if results and len(results) > 0:
            return results[0]
        return {}
    
    def print_analysis(self, result: HotwordTestResult):
        """打印分析结果"""
        if result is None:
            return
        
        comparison = result.compare()
        
        print_separator("结果分析")
        
        print(f"\n【无热词识别结果】: {comparison['text_without']}")
        print(f"【有热词识别结果】: {comparison['text_with']}")
        
        if comparison['expected']:
            print(f"【期望正确结果】: {comparison['expected']}")
        
        print(f"\n【是否有变化】: {'是' if comparison['changed'] else '否'}")
        
        if comparison['differences']:
            print(f"\n【差异详情】:")
            for diff in comparison['differences']:
                print(f"  位置 {diff['position']}: "
                      f"'{diff['without']}' -> '{diff['with']}'")
                if diff['context_before'] or diff['context_after']:
                    print(f"    上下文: ...{diff['context_before']}[{diff['without']}]{diff['context_after']}...")
        
        if comparison.get('length_difference'):
            print(f"\n【长度变化】: "
                  f"{comparison['length_difference']['without']} -> "
                  f"{comparison['length_difference']['with']}")
        
        if comparison['expected']:
            print(f"\n【准确率对比】:")
            print(f"  无热词准确率: {comparison['accuracy_without']:.2%}")
            print(f"  有热词准确率: {comparison['accuracy_with']:.2%}")
            
            if comparison['improvement'] > 0:
                print(f"  热词提升: +{comparison['improvement']:.2%}")
            elif comparison['improvement'] < 0:
                print(f"  热词下降: {comparison['improvement']:.2%}")
            else:
                print(f"  无变化")


def create_sample_hotword_file(filepath: str, hotwords: List[str] = None):
    """创建示例热词文件"""
    hotwords = hotwords or TEST_CONFIG["sample_hotwords"]
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for hw in hotwords:
            f.write(f"{hw}\n")
    
    logger.info(f"已创建热词文件: {filepath}")
    return filepath


def show_technical_analysis():
    """展示技术分析"""
    
    print_separator("热词增强技术原理 (基于 FunASR 源码)")
    
    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                        热词处理完整流程                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  【阶段1: 热词输入处理 (generate_hotwords_list)】                            │
│                                                                              │
│  支持三种输入格式:                                                           │
│  1. 本地 .txt 文件: 每行一个热词                                              │
│  2. URL 地址: 自动下载后解析                                                  │
│  3. 空格分隔字符串: 按空格分割为热词列表                                      │
│                                                                              │
│  处理流程:                                                                    │
│    热词文本 -> 字符列表 -> Token IDs (通过 CharTokenizer)                    │
│    最后添加 SOS token (起始标记)                                             │
│                                                                              │
│  代码位置:                                                                    │
│    funasr/models/seaco_paraformer/model.py:513                             │
│                                                                              │
│  示例:                                                                        │
│    热词 "邓郁松" -> ['邓', '郁', '松'] -> [3001, 3002, 3003]              │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  【阶段2: 热词编码 (_hotword_representation)】                               │
│                                                                              │
│  代码位置: funasr/models/seaco_paraformer/model.py:330                     │
│                                                                              │
│  Step 1: Token IDs -> Embedding                                             │
│    公式: hw_embed = decoder.embed(hotword_pad)                              │
│    形状: (num_hotwords, max_len, embed_dim)                                 │
│                                                                              │
│  Step 2: PackedSequence 处理变长序列                                         │
│    使用 LSTM 处理变长序列的标准做法                                          │
│                                                                              │
│  Step 3: LSTM 编码                                                           │
│    SeacoParaformer 使用 2 层 LSTM                                            │
│                                                                              │
│  Step 4: 取最后有效时间步作为热词的整体表示                                   │
│    公式: selected = hw_hidden[batch_indices, hotword_lengths - 1]          │
│    每个热词被编码为一个 256 维的向量                                         │
│                                                                              │
│  数学原理:                                                                    │
│    对于热词序列 [w_1, w_2, ..., w_T]:                                       │
│    e_i = Embedding(w_i)            # 嵌入向量                               │
│    h_i, c_i = LSTM(e_i, h_{i-1}, c_{i-1})  # LSTM 状态                    │
│    hotword_vec = h_T                 # 最后时间步的隐藏状态                  │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  【阶段3: 解码融合 (_seaco_decode_with_ASF)】                                │
│                                                                              │
│  代码位置: funasr/models/seaco_paraformer/model.py:234                     │
│                                                                              │
│  SeacoParaformer 三大创新机制:                                               │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ 创新1: ASF (Adaptive Score Filtering) 自适应过滤                    │   │
│  │                                                                       │   │
│  │  问题: 热词列表很大时，全部参与计算会很耗时                           │   │
│  │                                                                       │   │
│  │  解决:                                                                 │   │
│  │    Step 1: 计算热词相关性分数                                          │   │
│  │      hotword_scores = seaco_decoder.forward_asf6(...)               │   │
│  │                                                                       │   │
│  │    Step 2: 选择 top-N 最相关热词 (默认 50)                            │   │
│  │      dec_filter = topk(hotword_scores, nfilter)                      │   │
│  │                                                                       │   │
│  │    Step 3: 过滤热词表示                                                │   │
│  │      selected = selected[add_filter]                                  │   │
│  │                                                                       │   │
│  │  效果: 减少计算量，避免不相关热词的干扰                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ 创新2: SeACo (Semantic-Assisted Contrastive learning)              │   │
│  │                                                                       │   │
│  │  问题: 单一的 cross-attention 可能无法充分捕捉热词语义                │   │
│  │                                                                       │   │
│  │  解决: 从两个层面计算热词匹配                                          │   │
│  │                                                                       │   │
│  │    层面1: CIF 注意力 (声学层面)                                       │   │
│  │      cif_attended = seaco_decoder(contextual_info,                   │   │
│  │                                     pre_acoustic_embeds)             │   │
│  │                                                                       │   │
│  │    层面2: Decoder 注意力 (语义层面)                                   │   │
│  │      dec_attended = seaco_decoder(contextual_info,                   │   │
│  │                                     decoder_hidden)                   │   │
│  │                                                                       │   │
│  │    融合:                                                              │   │
│  │      merged = cif_attended + dec_attended                            │   │
│  │      dha_output = hotword_output_layer(merged)                       │   │
│  │                                                                       │   │
│  │  优势: 声学层面 + 语义层面的双重匹配，提高准确率                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ 创新3: NO_BIAS 动态决策机制                                          │   │
│  │                                                                       │   │
│  │  问题: 不是每个位置都需要热词增强                                      │   │
│  │                                                                       │   │
│  │  解决: 引入特殊的 NO_BIAS token (ID=8377)                            │   │
│  │                                                                       │   │
│  │    Step 1: 预测每个位置的 token                                        │   │
│  │      dha_ids = dha_output.max(-1)[-1]                                │   │
│  │                                                                       │   │
│  │    Step 2: 生成 mask                                                  │   │
│  │      dha_mask = (dha_ids == NO_BIAS_ID).int().unsqueeze(-1)         │   │
│  │      - mask=1: 不需要热词 (NO_BIAS)                                  │   │
│  │      - mask=0: 需要热词                                               │   │
│  │                                                                       │   │
│  │    Step 3: 最终融合                                                    │   │
│  │      logits = decoder_pred * dha_mask + dha_pred * (1-dha_mask)     │   │
│  │                                                                       │   │
│  │  效果: 每个位置独立决策是否使用热词，避免副作用                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  【预期效果示例】                                                            │
│                                                                              │
│  测试音频: "国务院发展研究中心市场经济研究所副所长邓郁松认为"               │
│                                                                              │
│  无热词时:                                                                   │
│    可能识别为: "国务院发展研究中心市场经济研究所副所长邓玉松认为"           │
│    错误: "郁" -> "玉" (同音字混淆)                                          │
│                                                                              │
│  有热词时:                                                                   │
│    正确识别为: "国务院发展研究中心市场经济研究所副所长邓郁松认为"           │
│    原因: 热词 "邓郁松" 提升了 "郁" 的概率分数                               │
│                                                                              │
│  技术原理:                                                                   │
│    1. 热词 "邓郁松" 被编码为一个 256 维向量                                 │
│    2. 解码到人名位置时，该热词的注意力权重较高                              │
│    3. 字符 "郁" 的概率被提升                                                │
│    4. 模型正确选择 "郁" 而非同音字 "玉"                                     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
    """)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='FunASR 热词增强对比测试',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认配置运行测试
  python hotword_test.py
  
  # 使用自定义音频和热词文件
  python hotword_test.py --audio my_audio.wav --hotword my_hotwords.txt
  
  # 使用本地模型
  python hotword_test.py --local_model /path/to/model
  
  # 仅显示技术分析
  python hotword_test.py --analysis_only
        """
    )
    
    parser.add_argument('--audio', type=str, default=None,
                        help='音频输入 (本地路径或 URL)')
    parser.add_argument('--hotword', type=str, default=None,
                        help='热词输入 (本地 .txt 文件路径、URL 或空格分隔字符串)')
    parser.add_argument('--model', type=str, default=None,
                        help=f'模型名称 (默认: {TEST_CONFIG["default_model"]})')
    parser.add_argument('--local_model', type=str, default=None,
                        help='本地模型路径')
    parser.add_argument('--model_revision', type=str, default='v2.0.4',
                        help='模型版本 (默认: v2.0.4)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='设备 (cpu 或 cuda, 默认: cpu)')
    parser.add_argument('--disable_pbar', action='store_true', default=False,
                        help='禁用进度条')
    parser.add_argument('--analysis_only', action='store_true', default=False,
                        help='仅显示技术分析，不运行实际测试')
    parser.add_argument('--create_hotword_file', type=str, default=None,
                        help='创建示例热词文件 (指定文件路径)')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                 FunASR 热词增强对比测试工具 v1.0                            ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  本工具用于:                                                                 ║
║  1. 对比同一个音频在有无热词时的转写结果                                     ║
║  2. 展示热词处理的完整技术流程                                               ║
║  3. 提供底层数据支撑的分析                                                   ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════╝
    """)
    
    if args.create_hotword_file:
        create_sample_hotword_file(args.create_hotword_file)
        return
    
    if args.analysis_only:
        show_technical_analysis()
        return
    
    show_technical_analysis()
    
    runner = HotwordTestRunner(args)
    
    if not runner.check_funasr_available():
        print_separator("FunASR 不可用")
        print("""
  检测到 FunASR 未安装或不可用。
  
  如果你想运行实际测试，请:
  1. 确保 FunASR 已正确安装
  2. 确保模型已下载或可通过网络访问
  
  当前模式: 仅显示技术分析
        """)
        return
    
    if not runner.load_model():
        print_separator("模型加载失败")
        print("""
  模型加载失败。可能的原因:
  1. 网络问题，无法从 ModelScope 下载模型
  2. 本地模型路径不存在
  3. 模型文件损坏
  
  建议:
  1. 检查网络连接
  2. 或使用 --local_model 指定已下载的模型路径
        """)
        return
    
    if args.audio:
        print_separator("使用自定义输入运行测试")
        
        test_case = {
            "name": "自定义测试",
            "audio_url": args.audio,
            "hotword_url": args.hotword,
            "description": "用户自定义输入",
        }
        
        result = runner.run_single_test(test_case)
        runner.print_analysis(result)
        
    else:
        print_separator("使用默认测试用例")
        
        for test_case in TEST_CONFIG["test_cases"]:
            result = runner.run_single_test(test_case)
            runner.print_analysis(result)
    
    print_separator("测试完成")
    print("""
  如需更多信息:
  - 运行 python hotword_test.py --help 查看帮助
  - 查看 hotword_analysis.md 获取详细技术文档
    """)


if __name__ == "__main__":
    main()
