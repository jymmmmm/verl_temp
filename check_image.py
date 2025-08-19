#!/usr/bin/env python3
"""
针对你的数据格式的VLM调试脚本
数据格式: data_source, prompt, image, ability, reward_model, extra_info
"""

import torch
import pandas as pd
from PIL import Image
import numpy as np
import os
import sys
import json
from pathlib import Path

def check_your_dataset_format(data_path, sample_count=5):
    """检查你的具体数据格式"""
    print("=" * 60)
    print("📁 检查你的数据集格式")
    print("=" * 60)
    
    # 尝试读取数据集
    try:
        train_file = os.path.join(data_path, "train.parquet")
        if os.path.exists(train_file):
            df = pd.read_parquet(train_file)
            print(f"✅ 成功读取训练集: {len(df)} 条数据")
        else:
            print(f"❌ 训练集不存在: {train_file}")
            return False
    except Exception as e:
        print(f"❌ 读取数据集失败: {e}")
        return False
    
    # 检查数据结构
    print(f"📋 数据集列名: {list(df.columns)}")
    
    # 检查必要的列
    required_columns = ['data_source', 'prompt', 'image', 'ability', 'reward_model', 'extra_info']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"❌ 缺少必要列: {missing_columns}")
        return False
    else:
        print(f"✅ 所有必要列都存在")
    
    # 详细检查前几个样本
    print(f"\n🔍 检查前 {sample_count} 个样本:")
    for i in range(min(sample_count, len(df))):
        row = df.iloc[i]
        print(f"\n--- 样本 {i+1} ---")
        
        # 检查数据源
        print(f"📦 数据源: {row['data_source']}")
        print(f"🎯 能力: {row['ability']}")
        
        # 检查prompt格式
        try:
            prompt = row['prompt']
            if isinstance(prompt, str):
                import ast
                prompt = ast.literal_eval(prompt)
            print(f"💬 Prompt格式: {type(prompt)}")
            if isinstance(prompt, list) and len(prompt) > 0:
                print(f"   角色: {prompt[0].get('role', 'N/A')}")
                content = prompt[0].get('content', '')
                print(f"   内容: {content[:50]}..." if len(content) > 50 else f"   内容: {content}")
            else:
                print(f"   ⚠️  Prompt格式异常: {prompt}")
        except Exception as e:
            print(f"   ❌ Prompt解析失败: {e}")
        
        # 检查图片数据 (注意：你的格式用的是"image"不是"images")
        try:
            images = row['image']
            if isinstance(images, str):
                import ast
                images = ast.literal_eval(images)
            
            print(f"🖼️  图片数据类型: {type(images)}")
            
            if isinstance(images, list):
                print(f"   图片数量: {len(images)}")
                for j, img_path in enumerate(images[:3]):  # 只检查前3张
                    print(f"   图片{j+1}: {img_path}")
                    if isinstance(img_path, str):
                        if os.path.exists(img_path):
                            try:
                                with Image.open(img_path) as img:
                                    print(f"     ✅ 图片正常: {img.size}, {img.mode}")
                            except Exception as e:
                                print(f"     ❌ 图片打开失败: {e}")
                        else:
                            print(f"     ❌ 图片文件不存在")
                    else:
                        print(f"     ⚠️  图片路径格式异常: {type(img_path)}")
            else:
                print(f"   ⚠️  图片数据格式异常: {images}")
        except Exception as e:
            print(f"   ❌ 图片数据解析失败: {e}")
        
        # 检查reward_model
        try:
            reward_model = row['reward_model']
            if isinstance(reward_model, str):
                import ast
                reward_model = ast.literal_eval(reward_model)
            print(f"🎯 奖励模型: {reward_model}")
        except Exception as e:
            print(f"   ❌ 奖励模型解析失败: {e}")
        
        # 检查extra_info
        try:
            extra_info = row['extra_info']
            if isinstance(extra_info, str):
                import ast
                extra_info = ast.literal_eval(extra_info)
            print(f"📝 额外信息: {list(extra_info.keys()) if isinstance(extra_info, dict) else type(extra_info)}")
            if isinstance(extra_info, dict):
                print(f"   难度: {extra_info.get('difficulty', 'N/A')}")
                print(f"   是否拆分问题: {extra_info.get('is_split_question', 'N/A')}")
        except Exception as e:
            print(f"   ❌ 额外信息解析失败: {e}")
    
    return True

def test_processor_with_your_data(model_path, data_path, sample_count=3):
    """测试处理器是否能正确处理你的数据格式"""
    print("\n" + "=" * 60)
    print("🔧 测试处理器处理你的数据格式")
    print("=" * 60)
    
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        print(f"✅ 成功加载处理器: {type(processor)}")
    except Exception as e:
        print(f"❌ 加载处理器失败: {e}")
        return False
    
    # 读取样本数据
    try:
        df = pd.read_parquet(os.path.join(data_path, "train.parquet"))
    except Exception as e:
        print(f"❌ 读取数据集失败: {e}")
        return False
    
    print(f"\n🧪 测试前 {sample_count} 个样本的处理:")
    
    for i in range(min(sample_count, len(df))):
        print(f"\n--- 样本 {i+1} ---")
        row = df.iloc[i]
        
        try:
            # 解析prompt
            prompt = row['prompt']
            if isinstance(prompt, str):
                import ast
                prompt = ast.literal_eval(prompt)
            
            # 解析images
            images = row['image']  # 注意：你的格式用的是"image"
            if isinstance(images, str):
                import ast
                images = ast.literal_eval(images)
            
            # 构造消息格式
            if isinstance(prompt, list) and len(prompt) > 0:
                # 你的数据格式已经是消息格式
                messages = prompt.copy()
                
                # 如果有图片，需要修改content格式
                if isinstance(images, list) and len(images) > 0:
                    content_parts = []
                    
                    # 添加图片
                    for img_path in images:
                        if isinstance(img_path, str) and os.path.exists(img_path):
                            content_parts.append({"type": "image", "image": img_path})
                    
                    # 添加原始文本
                    if messages[0].get('content'):
                        content_parts.append({"type": "text", "text": messages[0]['content']})
                    
                    # 更新消息格式
                    messages[0]['content'] = content_parts
                
                print(f"✅ 消息构造成功")
                
                # 处理文本模板
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                print(f"✅ 文本模板处理成功，长度: {len(text)}")
                print(f"📝 文本预览: {text[:100]}...")
                
                # 处理多模态输入
                if isinstance(images, list) and len(images) > 0:
                    valid_images = []
                    for img_path in images:
                        if isinstance(img_path, str) and os.path.exists(img_path):
                            try:
                                image = Image.open(img_path)
                                valid_images.append(image)
                                print(f"✅ 图片加载成功: {image.size}")
                            except Exception as e:
                                print(f"❌ 图片加载失败 {img_path}: {e}")
                    
                    if valid_images:
                        try:
                            model_inputs = processor(
                                text=[text], 
                                images=valid_images, 
                                return_tensors="pt"
                            )
                            
                            print(f"✅ 多模态处理成功")
                            print(f"📊 输出键: {list(model_inputs.keys())}")
                            
                            # 检查关键字段
                            if 'pixel_values' in model_inputs:
                                pixel_values = model_inputs['pixel_values']
                                print(f"📸 pixel_values: shape={pixel_values.shape}, dtype={pixel_values.dtype}")
                                print(f"📸 像素值范围: [{pixel_values.min():.3f}, {pixel_values.max():.3f}]")
                                
                                # 检查异常值
                                if pixel_values.max() > 10 or pixel_values.min() < -10:
                                    print(f"⚠️  像素值范围异常，可能存在预处理问题")
                                else:
                                    print(f"✅ 像素值范围正常")
                            else:
                                print("❌ 没有pixel_values字段")
                            
                            if 'image_grid_thw' in model_inputs:
                                image_grid_thw = model_inputs['image_grid_thw']
                                print(f"🎯 image_grid_thw: shape={image_grid_thw.shape}, values={image_grid_thw}")
                            
                            input_ids = model_inputs['input_ids']
                            print(f"📝 input_ids: shape={input_ids.shape}")
                            
                            # 检查图片token
                            if hasattr(processor, 'tokenizer'):
                                # 寻找图片相关的特殊token
                                special_tokens = [151655, 151656]  # Qwen2.5-VL的图片token
                                for token_id in special_tokens:
                                    token_count = (input_ids == token_id).sum().item()
                                    if token_count > 0:
                                        print(f"🔍 找到图片token {token_id}: {token_count} 个")
                                        break
                                else:
                                    print("⚠️  没有找到图片token")
                            
                        except Exception as e:
                            print(f"❌ 多模态处理失败: {e}")
                    else:
                        print("❌ 没有有效的图片")
                else:
                    print("⚠️  样本没有图片数据")
            else:
                print(f"❌ Prompt格式异常: {prompt}")
                
        except Exception as e:
            print(f"❌ 样本处理失败: {e}")
            import traceback
            traceback.print_exc()
    
    return True

def create_debug_summary(data_path):
    """创建调试摘要"""
    print("\n" + "=" * 60)
    print("📋 调试摘要")
    print("=" * 60)
    
    summary = {
        'data_path': data_path,
        'files_status': {},
        'data_format_check': False,
        'sample_count': 0,
        'image_status': {
            'total_samples_with_images': 0,
            'valid_images': 0,
            'invalid_images': 0
        }
    }
    
    # 检查文件状态
    for filename in ['train.parquet', 'test.parquet']:
        filepath = os.path.join(data_path, filename)
        if os.path.exists(filepath):
            try:
                df = pd.read_parquet(filepath)
                summary['files_status'][filename] = {
                    'exists': True,
                    'readable': True,
                    'rows': len(df),
                    'columns': len(df.columns)
                }
                if filename == 'train.parquet':
                    summary['sample_count'] = len(df)
            except Exception as e:
                summary['files_status'][filename] = {
                    'exists': True,
                    'readable': False,
                    'error': str(e)
                }
        else:
            summary['files_status'][filename] = {'exists': False}
    
    # 保存摘要
    summary_file = os.path.join(data_path, 'debug_summary.json')
    try:
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"📋 调试摘要已保存: {summary_file}")
    except Exception as e:
        print(f"⚠️  无法保存调试摘要: {e}")
    
    return summary

def main():
    """主函数"""
    # 配置路径
    DATA_PATH = "/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3"
    MODEL_PATH = "/home/ma-user/work/haozhe/yiming/data/qwen2_5_7b"
    
    if len(sys.argv) > 1:
        DATA_PATH = sys.argv[1]
    if len(sys.argv) > 2:
        MODEL_PATH = sys.argv[2]
    
    print("🔍 针对你的数据格式的VLM调试工具")
    print("=" * 60)
    print(f"📁 数据路径: {DATA_PATH}")
    print(f"🤖 模型路径: {MODEL_PATH}")
    
    # 检查路径
    if not os.path.exists(DATA_PATH):
        print(f"❌ 数据路径不存在: {DATA_PATH}")
        return
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型路径不存在: {MODEL_PATH}")
        return
    
    # 1. 检查数据格式
    print(f"\n{'='*60}")
    print("🔍 第一步：检查数据格式")
    print(f"{'='*60}")
    
    if not check_your_dataset_format(DATA_PATH):
        print("❌ 数据格式检查失败，请修复数据格式后重试")
        return
    
    # 2. 测试处理器
    print(f"\n{'='*60}")
    print("🔧 第二步：测试处理器")
    print(f"{'='*60}")
    
    if not test_processor_with_your_data(MODEL_PATH, DATA_PATH):
        print("❌ 处理器测试失败")
        return
    
    # 3. 创建调试摘要
    summary = create_debug_summary(DATA_PATH)
    
    # 4. 给出建议
    print(f"\n{'='*60}")
    print("💡 调试结果和建议")
    print(f"{'='*60}")
    
    if all(f.get('readable', False) for f in summary['files_status'].values() if f.get('exists', False)):
        print("✅ 数据文件格式正常")
    else:
        print("❌ 部分数据文件有问题，建议运行修复工具")
    
    print(f"\n🎯 关键检查点:")
    print(f"1. 数据使用 'image' 字段（不是'images'）")
    print(f"2. prompt已经是消息格式")
    print(f"3. 图片路径是否有效")
    print(f"4. pixel_values范围是否正常")
    
    print(f"\n🚀 下一步:")
    if summary['files_status'].get('train.parquet', {}).get('readable', False):
        print("✅ 数据文件正常，可以开始训练")
        print("建议运行修正的训练脚本，确保:")
        print("- 启用KL损失 (use_kl_loss=True)")
        print("- 降低学习率 (5e-7)")
        print("- 适当的梯度裁剪 (0.5)")
    else:
        print("❌ 需要先修复数据文件")
        print("运行: python parquet_repair_tool.py")

if __name__ == "__main__":
    main()