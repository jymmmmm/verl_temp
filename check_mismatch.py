#!/usr/bin/env python3
"""
正确的Qwen2.5-VL验证逻辑
按照模型forward方法的实际验证方式
"""

import torch
from transformers import AutoProcessor
import datasets
from tqdm import tqdm

def simulate_vision_model_output(pixel_values, image_grid_thw, spatial_merge_size=2):
    """
    模拟vision model的输出特征数量
    根据Qwen2.5-VL的实现，vision model会进行spatial merge
    """
    if pixel_values is None or image_grid_thw is None:
        return 0
    
    # pixel_values shape: [num_patches, hidden_size]
    # 经过vision transformer + spatial merge后的特征数量
    total_features = 0
    
    for i in range(image_grid_thw.shape[0]):
        t, h, w = image_grid_thw[i]
        # spatial merge: 将相邻的patch合并
        merged_h = h // spatial_merge_size
        merged_w = w // spatial_merge_size
        features_per_image = t * merged_h * merged_w
        total_features += features_per_image
    
    return total_features

def validate_qwen_token_feature_match(processor, sample_data, verbose=True):
    """
    按照Qwen2.5-VL forward方法的逻辑验证token-feature匹配
    """
    try:
        # 处理数据
        messages = sample_data.get("prompt", [])
        images = sample_data.get("image", [])
        
        if not isinstance(images, list):
            images = [images]
        
        from verl.utils.dataset.vision_utils import process_image
        processed_image = process_image(images[0])
        
        # 处理messages格式
        for message in messages:
            content = message["content"]
            if isinstance(content, str) and "<image>" in content:
                parts = content.split("<image>")
                content_list = []
                if parts[0].strip():
                    content_list.append({"type": "text", "text": parts[0]})
                content_list.append({"type": "image"})
                if len(parts) > 1 and parts[1].strip():
                    content_list.append({"type": "text", "text": parts[1]})
                message["content"] = content_list
        
        # 使用processor处理
        raw_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        model_inputs = processor(text=[raw_prompt], images=[processed_image], return_tensors="pt")
        
        # 获取关键数据
        input_ids = model_inputs["input_ids"]
        pixel_values = model_inputs.get("pixel_values")
        image_grid_thw = model_inputs.get("image_grid_thw")
        
        # 按照forward方法的逻辑计算
        image_token_id = getattr(processor.tokenizer, 'image_token_id', 151655)
        
        # 1. 计算整个序列中的image token数量
        n_image_tokens = (input_ids == image_token_id).sum().item()
        
        # 2. 模拟vision model的输出特征数量
        spatial_merge_size = getattr(processor.image_processor, 'merge_size', 2)
        n_image_features = simulate_vision_model_output(pixel_values, image_grid_thw, spatial_merge_size)
        
        # 3. 验证匹配
        is_match = (n_image_tokens == n_image_features)
        
        if verbose:
            print(f"=== Qwen2.5-VL验证结果 ===")
            print(f"整个序列中的image tokens (n_image_tokens): {n_image_tokens}")
            print(f"模拟vision model输出特征数 (n_image_features): {n_image_features}")
            print(f"匹配状态: {'✅ 匹配' if is_match else '❌ 不匹配'}")
            
            if not is_match:
                print(f"差异: {n_image_tokens - n_image_features}")
            
            # 显示详细信息
            if pixel_values is not None:
                print(f"Pixel values shape: {pixel_values.shape}")
            if image_grid_thw is not None:
                print(f"Image grid thw: {image_grid_thw}")
                print(f"Spatial merge size: {spatial_merge_size}")
        
        return {
            'n_image_tokens': n_image_tokens,
            'n_image_features': n_image_features,
            'is_match': is_match,
            'pixel_values_shape': pixel_values.shape if pixel_values is not None else None,
            'image_grid_thw': image_grid_thw.tolist() if image_grid_thw is not None else None
        }
        
    except Exception as e:
        if verbose:
            print(f"验证过程出错: {e}")
        return {
            'n_image_tokens': 0,
            'n_image_features': 0,
            'is_match': False,
            'error': str(e)
        }

def check_dataset_qwen_style(data_files, processor, max_samples=100, detailed_log=True):
    """
    按照Qwen2.5-VL的方式检查数据集
    """
    print("=== 按照Qwen2.5-VL Forward逻辑检查数据集 ===")
    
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
    error_count = 0
    mismatch_details = []
    
    for i in tqdm(range(check_samples), desc="验证样本"):
        sample = dict(dataset[i])
        
        result = validate_qwen_token_feature_match(processor, sample, verbose=False)
        
        if 'error' in result:
            error_count += 1
            if detailed_log and error_count <= 3:
                print(f"\n样本 {i} 处理出错: {result['error']}")
        elif result['is_match']:
            match_count += 1
        else:
            mismatch_count += 1
            mismatch_details.append({
                'index': i,
                'n_image_tokens': result['n_image_tokens'],
                'n_image_features': result['n_image_features'],
                'diff': result['n_image_tokens'] - result['n_image_features'],
                'pixel_values_shape': result['pixel_values_shape'],
                'image_grid_thw': result['image_grid_thw']
            })
            
            # 打印前几个不匹配样本的详情
            if detailed_log and len(mismatch_details) <= 5:
                print(f"\n--- 不匹配样本 {i} ---")
                validate_qwen_token_feature_match(processor, sample, verbose=True)
    
    # 结果统计
    print(f"\n=== 检查结果 ===")
    print(f"总检查样本: {check_samples}")
    print(f"匹配样本: {match_count} ({match_count/check_samples*100:.2f}%)")
    print(f"不匹配样本: {mismatch_count} ({mismatch_count/check_samples*100:.2f}%)")
    print(f"错误样本: {error_count} ({error_count/check_samples*100:.2f}%)")
    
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
        
        # token数量分布
        token_counts = {}
        feature_counts = {}
        for detail in mismatch_details:
            tokens = detail['n_image_tokens']
            features = detail['n_image_features']
            token_counts[tokens] = token_counts.get(tokens, 0) + 1
            feature_counts[features] = feature_counts.get(features, 0) + 1
        
        print(f"\nToken数量分布（不匹配样本）:")
        for tokens, count in sorted(token_counts.items()):
            print(f"  {tokens}个tokens: {count}个样本")
        
        print(f"\n特征数量分布（不匹配样本）:")
        for features, count in sorted(feature_counts.items()):
            print(f"  {features}个features: {count}个样本")
        
        # 显示前10个不匹配样本索引
        mismatch_indices = [detail['index'] for detail in mismatch_details[:10]]
        print(f"\n前10个不匹配样本索引: {mismatch_indices}")
    
    return {
        'match_count': match_count,
        'mismatch_count': mismatch_count,
        'error_count': error_count,
        'mismatch_details': mismatch_details
    }

def create_qwen_filtered_dataset(data_files, processor, output_file):
    """
    按照Qwen2.5-VL的验证逻辑创建过滤后的数据集
    """
    print("=== 创建按Qwen2.5-VL验证逻辑过滤的数据集 ===")
    
    # 加载数据
    if not isinstance(data_files, list):
        data_files = [data_files]
    
    dataframes = []
    for data_file in data_files:
        df = datasets.load_dataset("parquet", data_files=data_file)["train"]
        dataframes.append(df)
    dataset = datasets.concatenate_datasets(dataframes)
    
    print(f"原始数据集大小: {len(dataset)}")
    
    valid_indices = []
    
    for i in tqdm(range(len(dataset)), desc="过滤样本"):
        sample = dict(dataset[i])
        
        result = validate_qwen_token_feature_match(processor, sample, verbose=False)
        
        if result['is_match'] and 'error' not in result:
            valid_indices.append(i)
    
    # 创建过滤后的数据集
    filtered_dataset = dataset.select(valid_indices)
    
    print(f"过滤后数据集大小: {len(filtered_dataset)}")
    print(f"保留比例: {len(filtered_dataset)/len(dataset)*100:.2f}%")
    
    # 保存
    filtered_dataset.to_parquet(output_file)
    print(f"过滤后数据集已保存到: {output_file}")
    
    return filtered_dataset

# 简单的验证函数，用于集成到现有的数据预处理中
def simple_qwen_validation(processor, input_ids, pixel_values, image_grid_thw):
    """
    简单的验证函数，可以直接用在数据预处理的__getitem__中
    
    Returns:
        bool: 是否匹配
    """
    try:
        if pixel_values is None or image_grid_thw is None:
            return True
        
        # 计算token数量
        image_token_id = getattr(processor.tokenizer, 'image_token_id', 151655)
        n_image_tokens = (input_ids == image_token_id).sum().item()
        
        # 计算预期特征数量
        spatial_merge_size = getattr(processor.image_processor, 'merge_size', 2)
        n_image_features = simulate_vision_model_output(pixel_values, image_grid_thw, spatial_merge_size)
        
        return n_image_tokens == n_image_features
        
    except Exception:
        return False

if __name__ == "__main__":
    # 使用示例
    from transformers import AutoProcessor
    
    processor = AutoProcessor.from_pretrained("/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b")
    
    # 先测试单个样本
    print("=== 测试单个样本 ===")
    # 这里使用你之前的样本
    
    # 然后检查数据集
    results = check_dataset_qwen_style(
        data_files=["/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3/train.parquet"],
        processor=processor,
        max_samples=10000,
        detailed_log=True
    )
    
    # 如果需要，创建过滤后的数据集
    if results['mismatch_count'] > 0:
        print(f"\n发现 {results['mismatch_count']} 个不匹配样本，建议创建过滤后的数据集")
        # create_qwen_filtered_dataset(
        #     data_files=["your_data.parquet"],
        #     processor=processor,
        #     output_file="qwen_filtered_data.parquet"
        # )