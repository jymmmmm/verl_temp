#!/usr/bin/env python3
"""
修复后的VisualWebInstruct数据集token长度分析脚本
"""

import pandas as pd
import numpy as np
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import argparse
import os

def analyze_token_lengths(data_file, sample_size=100):
    """分析token长度分布"""
    
    # 加载tokenizer（使用本地的tokenizer）
    print("加载tokenizer...")
    tokenizer_path = "/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b"
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, 
        trust_remote_code=True
    )
    
    # 读取数据
    print(f"读取数据文件: {data_file}")
    df = pd.read_parquet(data_file)
    print(f"数据总量: {len(df)} 条")
    
    # 随机采样进行分析（避免处理时间过长）
    if len(df) > sample_size:
        print(f"随机采样 {sample_size} 条数据进行分析...")
        df_sample = df.sample(n=sample_size, random_state=42)
    else:
        df_sample = df
    
    # 分析每条数据的token长度
    token_lengths = []
    prompt_lengths = []
    image_counts = []
    long_samples = []  # 保存特别长的样本用于详细分析
    
    instruction_following = "Please reason step by step, and put your final answer within \\boxed{}."
    
    print("分析token长度...")
    for idx, row in df_sample.iterrows():
        try:
            # 获取prompt内容 - 适配你的数据结构
            if isinstance(row['prompt'], list) and len(row['prompt']) > 0:
                prompt_content = row['prompt'][0].get('content', '')
            else:
                prompt_content = str(row['prompt'])
            
            # 如果prompt_content为空，尝试从extra_info中获取question
            if not prompt_content.strip() and 'extra_info' in row:
                extra_info = row['extra_info']
                if isinstance(extra_info, dict):
                    prompt_content = extra_info.get('question', '')
            
            # ✅ 修复：获取图像信息 - 使用正确的字段名'images'
            images = row.get('image', [])
            if isinstance(images, str):
                if images.strip():
                    images = [images]  # 单个图像字符串转为列表
                else:
                    images = []
            elif not isinstance(images, list):
                images = []
            
            image_count = len(images)
            image_counts.append(image_count)
            
            # 构建完整的prompt（模拟训练时的处理）
            full_prompt = prompt_content
            if images:
                if image_count == 1:
                    full_prompt = "<image> " + full_prompt
                else:
                    full_prompt = " ".join(["<image>"] * image_count) + " " + full_prompt
            
            # 添加指令
            full_prompt = full_prompt + ' ' + instruction_following
            
            # 计算token长度
            tokens = tokenizer.encode(full_prompt, add_special_tokens=True)
            token_length = len(tokens)
            
            token_lengths.append(token_length)
            prompt_lengths.append(len(prompt_content))
            
            # 如果token长度特别长，保存详细信息
            if token_length > 20000:
                long_samples.append({
                    'idx': idx,
                    'token_length': token_length,
                    'prompt_length': len(prompt_content),
                    'image_count': image_count,
                    'prompt_preview': prompt_content[:500] + '...' if len(prompt_content) > 500 else prompt_content,
                    'full_prompt_preview': full_prompt[:500] + '...' if len(full_prompt) > 500 else full_prompt
                })
            
        except Exception as e:
            print(f"处理索引 {idx} 时出错: {e}")
            continue
    
    # 统计分析
    token_lengths = np.array(token_lengths)
    prompt_lengths = np.array(prompt_lengths)
    image_counts = np.array(image_counts)
    
    print("\n=== Token长度统计 ===")
    print(f"样本数量: {len(token_lengths)}")
    print(f"Token长度 - 平均值: {np.mean(token_lengths):.1f}")
    print(f"Token长度 - 中位数: {np.median(token_lengths):.1f}")
    print(f"Token长度 - 最小值: {np.min(token_lengths)}")
    print(f"Token长度 - 最大值: {np.max(token_lengths)}")
    print(f"Token长度 - 标准差: {np.std(token_lengths):.1f}")
    
    # 分位数分析
    percentiles = [50, 75, 90, 95, 99, 99.9]
    print(f"\nToken长度分位数:")
    for p in percentiles:
        print(f"  {p}%: {np.percentile(token_lengths, p):.0f}")
    
    # 长度分布
    print(f"\nToken长度分布:")
    ranges = [(0, 1000), (1000, 5000), (5000, 10000), (10000, 20000), (20000, float('inf'))]
    for min_len, max_len in ranges:
        if max_len == float('inf'):
            count = np.sum(token_lengths >= min_len)
            print(f"  {min_len}+ tokens: {count} 条 ({count/len(token_lengths)*100:.1f}%)")
        else:
            count = np.sum((token_lengths >= min_len) & (token_lengths < max_len))
            print(f"  {min_len}-{max_len} tokens: {count} 条 ({count/len(token_lengths)*100:.1f}%)")
    
    print(f"\n=== 原始Prompt长度统计 ===")
    print(f"Prompt字符长度 - 平均值: {np.mean(prompt_lengths):.1f}")
    print(f"Prompt字符长度 - 中位数: {np.median(prompt_lengths):.1f}")
    print(f"Prompt字符长度 - 最大值: {np.max(prompt_lengths)}")
    
    print(f"\n=== 图像数量统计 ===")
    image_counter = Counter(image_counts)
    for img_count in sorted(image_counter.keys()):
        count = image_counter[img_count]
        print(f"  {img_count} 张图像: {count} 条 ({count/len(image_counts)*100:.1f}%)")
    
    # 🔍 调试：检查前几个样本的图片字段内容
    print(f"\n=== 🔍 调试信息：前5个样本的图片字段 ===")
    for i, (idx, row) in enumerate(df_sample.head(5).iterrows()):
        print(f"样本 {i+1} (索引 {idx}):")
        images = row.get('image', 'FIELD_NOT_FOUND')
        print(f"  images字段: {type(images)} = {images}")
        if isinstance(images, list):
            print(f"  列表长度: {len(images)}")
            if len(images) > 0:
                print(f"  第一个元素类型: {type(images[0])}")
        print()
    
    # 分析特别长的样本
    if long_samples:
        print(f"\n=== 特别长的样本分析 (>20K tokens) ===")
        print(f"找到 {len(long_samples)} 条特别长的样本:")
        for i, sample in enumerate(long_samples[:5]):  # 只显示前5条
            print(f"\n样本 {i+1}:")
            print(f"  索引: {sample['idx']}")
            print(f"  Token长度: {sample['token_length']}")
            print(f"  原始Prompt长度: {sample['prompt_length']} 字符")
            print(f"  图像数量: {sample['image_count']}")
            print(f"  Prompt预览: {sample['prompt_preview']}")
    
    # 可视化（可选）
    try:
        plt.figure(figsize=(15, 10))
        
        # Token长度分布直方图
        plt.subplot(2, 2, 1)
        plt.hist(token_lengths, bins=50, alpha=0.7, edgecolor='black')
        plt.xlabel('Token Length')
        plt.ylabel('Frequency')
        plt.title('Token Length Distribution')
        plt.axvline(np.mean(token_lengths), color='red', linestyle='--', label=f'Mean: {np.mean(token_lengths):.0f}')
        plt.axvline(np.median(token_lengths), color='green', linestyle='--', label=f'Median: {np.median(token_lengths):.0f}')
        plt.legend()
        
        # Token长度 vs 图像数量
        plt.subplot(2, 2, 2)
        plt.scatter(image_counts, token_lengths, alpha=0.6)
        plt.xlabel('Number of Images')
        plt.ylabel('Token Length')
        plt.title('Token Length vs Number of Images')
        
        # Token长度 vs Prompt字符长度
        plt.subplot(2, 2, 3)
        plt.scatter(prompt_lengths, token_lengths, alpha=0.6)
        plt.xlabel('Prompt Character Length')
        plt.ylabel('Token Length')
        plt.title('Token Length vs Prompt Character Length')
        
        # Token长度箱线图（按图像数量分组）
        plt.subplot(2, 2, 4)
        unique_img_counts = sorted(list(set(image_counts)))
        data_for_box = [token_lengths[image_counts == img_count] for img_count in unique_img_counts]
        plt.boxplot(data_for_box, tick_labels=unique_img_counts)  # 修复matplotlib警告
        plt.xlabel('Number of Images')
        plt.ylabel('Token Length')
        plt.title('Token Length Distribution by Image Count')
        
        plt.tight_layout()
        plt.savefig('token_length_analysis.png', dpi=300, bbox_inches='tight')
        print(f"\n图表已保存为: token_length_analysis.png")
        
    except Exception as e:
        print(f"可视化失败: {e}")
    
    return {
        'token_lengths': token_lengths,
        'prompt_lengths': prompt_lengths,
        'image_counts': image_counts,
        'long_samples': long_samples
    }

def analyze_raw_dataset(dataset_name="jymmmmm/VWI-verified", sample_size=100):
    """分析原始HuggingFace数据集"""
    print(f"加载原始数据集: {dataset_name}")
    
    # 设置HF_HOME
    os.environ["HF_HOME"] = "/home/ma-user/work/haozhe/yiming/data/huggingface"
    
    try:
        import datasets
        dataset = datasets.load_dataset(dataset_name)
        
        if 'train' in dataset:
            main_dataset = dataset['train']
        else:
            main_split = list(dataset.keys())[0]
            main_dataset = dataset[main_split]
        
        print(f"原始数据集总量: {len(main_dataset)}")
        
        # 加载本地tokenizer进行token分析
        tokenizer_path = "/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        
        # 检查数据结构
        print("\n数据结构分析:")
        if len(main_dataset) > 0:
            sample = main_dataset[0]
            print(f"字段: {list(sample.keys())}")
            
            # 显示一个完整的样本
            print(f"\n样本示例:")
            for key, value in sample.items():
                if isinstance(value, str) and len(value) > 100:
                    print(f"  {key}: {str(value)[:100]}...")
                else:
                    print(f"  {key}: {value}")
            
            # 检查question长度分布
            question_lengths = []
            token_lengths = []  # 添加token长度统计
            difficulty_dist = {}
            image_counts = []
            
            sample_indices = np.random.choice(len(main_dataset), min(sample_size, len(main_dataset)), replace=False)
            
            instruction_following = "Please reason step by step, and put your final answer within \\boxed{}."
            
            # for idx in sample_indices:
            #     example = main_dataset[idx]
                
            #     # 分析question长度
            #     question = example.get('question', '')
            #     question_lengths.append(len(question))
                
            #     # ✅ 修复：使用正确的字段名'images'
            #     images = example.get('images', [])
            #     if isinstance(images, list):
            #         img_count = len(images)
            #     elif images:
            #         img_count = 1
            #     else:
            #         img_count = 0
                
            #     prompt = question
            #     if img_count > 0:
            #         if img_count == 1:
            #             prompt = "<image> " + prompt
            #         else:
            #             prompt = " ".join(["<image>"] * img_count) + " " + prompt
                
            #     full_prompt = prompt + ' ' + instruction_following
                
            #     # 计算token长度
            #     tokens = tokenizer.encode(full_prompt, add_special_tokens=True)
            #     token_lengths.append(len(tokens))
                
            #     # 分析difficulty
            #     diff = example.get('difficulty', 0)
            #     difficulty_dist[diff] = difficulty_dist.get(diff, 0) + 1
                
            #     image_counts.append(img_count)
            
            print(f"\n原始question字符长度统计 (样本数: {len(question_lengths)}):")
            print(f"  平均: {np.mean(question_lengths):.1f}")
            print(f"  中位数: {np.median(question_lengths):.1f}")
            print(f"  最大: {np.max(question_lengths)}")
            print(f"  最小: {np.min(question_lengths)}")
            
            print(f"\n预处理后token长度统计:")
            print(f"  平均: {np.mean(token_lengths):.1f}")
            print(f"  中位数: {np.median(token_lengths):.1f}")
            print(f"  最大: {np.max(token_lengths)}")
            print(f"  最小: {np.min(token_lengths)}")
            
            # Token长度分布
            percentiles = [50, 75, 90, 95, 99]
            print(f"\nToken长度分位数:")
            for p in percentiles:
                print(f"  {p}%: {np.percentile(token_lengths, p):.0f}")
            
            print(f"\n难度分布:")
            for diff, count in sorted(difficulty_dist.items()):
                print(f"  难度 {diff}: {count} 条")
            
            print(f"\n图像数量分布:")
            image_counter = Counter(image_counts)
            for img_count in sorted(image_counter.keys()):
                count = image_counter[img_count]
                print(f"  {img_count} 张图像: {count} 条")
            
            # 找出最长token的样本
            max_token_idx = np.argmax(token_lengths)
            max_sample_idx = sample_indices[max_token_idx]
            max_example = main_dataset[max_sample_idx]
            
            print(f"\n最长token样本分析:")
            print(f"  Token长度: {token_lengths[max_token_idx]}")
            print(f"  Question字符长度: {len(max_example.get('question', ''))}")
            print(f"  图像数量: {image_counts[max_token_idx]}")
            print(f"  Question内容预览: {max_example.get('question', '')[:300]}...")
        
    except Exception as e:
        print(f"加载原始数据集失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description='分析数据集中的token长度分布')
    parser.add_argument('--data_file', 
                       default='/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3/train.parquet',
                       help='处理后的数据文件路径')
    parser.add_argument('--raw_dataset', 
                       default='jymmmmm/VWI-verified',
                       help='原始HuggingFace数据集名称')
    parser.add_argument('--sample_size', type=int, default=10000,
                       help='分析的样本数量')
    parser.add_argument('--analyze_raw', action='store_true',
                       help='分析原始数据集')
    
    args = parser.parse_args()
    
    if args.analyze_raw:
        print("=== 分析原始数据集 ===")
        analyze_raw_dataset(args.raw_dataset, args.sample_size)
        print("\n" + "="*50 + "\n")
    
    if os.path.exists(args.data_file):
        print("=== 分析处理后的数据集 ===")
        result = analyze_token_lengths(args.data_file, args.sample_size)
    else:
        print(f"处理后的数据文件不存在: {args.data_file}")
        if not args.analyze_raw:
            print("请先运行预处理脚本或使用 --analyze_raw 分析原始数据")
    
    print(f"\n分析完成！")
    print(f"如果需要查看更多样本，可以增加 --sample_size 参数")

if __name__ == "__main__":
    main()