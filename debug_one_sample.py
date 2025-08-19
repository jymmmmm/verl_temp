#!/usr/bin/env python3
"""
正确的Token-Feature匹配验证
基于对Qwen2.5-VL实际行为的理解
"""

import torch
import re
from transformers import AutoProcessor
import datasets


def check_dataset_with_correct_logic(data_files, processor, max_samples=100, detailed_log=True):
    """
    使用正确逻辑检查数据集
    """
    print("=== 使用正确逻辑检查数据集 ===")
    
    # 加载数据
    if not isinstance(data_files, list):
        data_files = [data_files]
    
    dataframes = []
    for data_file in data_files:
        df = datasets.load_dataset("parquet", data_files=data_file)["train"]
        dataframes.append(df)
    dataset = datasets.concatenate_datasets(dataframes)
    
    total_samples = len(dataset)
    check_samples = min(max_samples, total_samples)
    
    print(f"数据集总样本数: {total_samples}")
    print(f"将检查样本数: {check_samples}\n")
    
    # 统计结果
    match_count = 0
    mismatch_count = 0
    mismatch_details = []
    

    
    # 结果统计
    print(f"\n=== 检查结果 ===")
    print(f"总检查样本: {check_samples}")
    print(f"匹配样本: {match_count} ({match_count/check_samples*100:.2f}%)")
    print(f"不匹配样本: {mismatch_count} ({mismatch_count/check_samples*100:.2f}%)")
    
    if mismatch_details:
        print(f"\n=== 不匹配模式分析 ===")
        
        # 差异分布
        diff_counts = {}
        for detail in mismatch_details:
            diff = detail['diff']
            diff_counts[diff] = diff_counts.get(diff, 0) + 1
        
        print("差异分布:")
        for diff, count in sorted(diff_counts.items()):
            print(f"  差异{diff:+d}: {count}个样本")
        
        # 图像尺寸分析
        size_analysis = {}
        for detail in mismatch_details:
            size = str(detail['image_size'])
            size_analysis[size] = size_analysis.get(size, 0) + 1
        
        print(f"\n图像尺寸分布（不匹配样本）:")
        for size, count in sorted(size_analysis.items()):
            print(f"  {size}: {count}个样本")
        
        # 显示前10个不匹配样本索引
        mismatch_indices = [detail['index'] for detail in mismatch_details[:10]]
        print(f"\n前10个不匹配样本索引: {mismatch_indices}")
    
    return {
        'match_count': match_count,
        'mismatch_count': mismatch_count,
        'mismatch_details': mismatch_details
    }



if __name__ == "__main__":
    # 使用示例
    from transformers import AutoProcessor
    
    processor = AutoProcessor.from_pretrained("/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b")
    
    # 检查数据集
    results = check_dataset_with_correct_logic(
        data_files=["/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3/train.parquet"],
        processor=processor,
        max_samples=10000,
        detailed_log=True
    )
    