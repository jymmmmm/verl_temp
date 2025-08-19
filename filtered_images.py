#!/usr/bin/env python3
"""
修复保存问题的多线程PIL图像过滤器
使用正确的追加保存策略
"""

import pandas as pd
import numpy as np
from PIL import Image
import base64
import io
import datasets
from datasets import Dataset
from typing import List, Tuple, Any, Optional
import argparse
import os
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from queue import Queue
import gc
import tempfile

def convert_pil_to_base64(pil_image: Image.Image, format: str = 'PNG') -> str:
    """Convert PIL Image to base64 string"""
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return img_str

def convert_any_to_pil(img_data: Any) -> Tuple[Optional[Image.Image], str]:
    """将各种格式的图像数据转换为PIL图像"""
    try:
        if isinstance(img_data, Image.Image):
            return img_data, "PIL"
        elif isinstance(img_data, str):
            if img_data.startswith('data:image'):
                base64_data = img_data.split(',', 1)[1]
            else:
                base64_data = img_data
            img_bytes = base64.b64decode(base64_data)
            pil_img = Image.open(io.BytesIO(img_bytes))
            return pil_img, "base64"
        elif isinstance(img_data, np.ndarray):
            if len(img_data.shape) >= 2:
                if img_data.dtype != np.uint8:
                    img_data = (img_data * 255).astype(np.uint8) if img_data.max() <= 1.0 else img_data.astype(np.uint8)
                pil_img = Image.fromarray(img_data)
                return pil_img, "numpy"
            else:
                return None, "invalid_dims"
        else:
            return None, "unsupported_type"
    except Exception as e:
        return None, f"error"

def process_single_image(img_data: Any, min_size: int, max_size: Optional[int]) -> Tuple[Optional[str], str]:
    """处理单个图像的工作函数（线程安全）"""
    try:
        pil_img, convert_status = convert_any_to_pil(img_data)
        if pil_img is None:
            return None, f"转换失败_{convert_status}"
        
        width, height = pil_img.size
        if width < min_size or height < min_size:
            return None, f"太小_{width}x{height}"
        if max_size is not None and (width > max_size or height > max_size):
            return None, f"太大_{width}x{height}"
        
        base64_str = convert_pil_to_base64(pil_img)
        return base64_str, f"成功_{width}x{height}"
    
    except Exception as e:
        return None, f"异常_{str(e)}"

def process_images_batch_threaded(images_batch: List[Tuple[int, List[Any]]], 
                                 min_size: int, 
                                 max_size: Optional[int],
                                 max_workers: int = 8) -> List[Tuple[int, List[str], dict]]:
    """使用多线程处理一批样本的图像"""
    results = []
    
    # 准备所有图像处理任务
    tasks = []
    task_to_sample = {}
    
    for sample_idx, images in images_batch:
        for img_idx, img_data in enumerate(images):
            task_id = len(tasks)
            tasks.append((img_data, min_size, max_size))
            task_to_sample[task_id] = (sample_idx, img_idx)
    
    # 多线程处理所有图像
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(process_single_image, img_data, min_size, max_size): task_id
            for task_id, (img_data, min_size, max_size) in enumerate(tasks)
        }
        
        task_results = {}
        for future in as_completed(future_to_task):
            task_id = future_to_task[future]
            try:
                base64_str, status = future.result()
                task_results[task_id] = (base64_str, status)
            except Exception as e:
                task_results[task_id] = (None, f"线程异常_{str(e)}")
    
    # 组织结果按样本
    sample_results = {}
    for sample_idx, images in images_batch:
        sample_results[sample_idx] = {
            'processed_images': [],
            'stats': {'total': len(images), 'valid': 0, 'invalid': 0}
        }
    
    # 填充结果
    for task_id, (base64_str, status) in task_results.items():
        sample_idx, img_idx = task_to_sample[task_id]
        
        if base64_str is not None:
            sample_results[sample_idx]['processed_images'].append(base64_str)
            sample_results[sample_idx]['stats']['valid'] += 1
        else:
            sample_results[sample_idx]['stats']['invalid'] += 1
    
    # 转换为返回格式
    for sample_idx, images in images_batch:
        result = sample_results[sample_idx]
        results.append((sample_idx, result['processed_images'], result['stats']))
    
    return results

class BatchSaver:
    """批量保存器 - 解决保存覆盖问题"""
    
    def __init__(self, output_file: str):
        self.output_file = output_file
        self.temp_files = []
        self.temp_dir = tempfile.mkdtemp(prefix="batch_saver_")
        self.batch_count = 0
        
    def save_batch(self, samples: List[dict]) -> bool:
        """保存一个批次到临时文件"""
        if not samples:
            return True
            
        try:
            # 🚀 修复：保存到临时文件而不是覆盖最终文件
            temp_file = os.path.join(self.temp_dir, f"batch_{self.batch_count:06d}.parquet")
            batch_dataset = Dataset.from_list(samples)
            batch_dataset.to_parquet(temp_file)
            
            self.temp_files.append(temp_file)
            self.batch_count += 1
            print(f"   ✅ 批次 {self.batch_count} 保存到临时文件: {len(samples)} 样本")
            return True
            
        except Exception as e:
            print(f"   ❌ 批次保存失败: {e}")
            return False
    
    def finalize(self) -> bool:
        """合并所有临时文件到最终输出"""
        if not self.temp_files:
            print("   ⚠️  没有临时文件需要合并")
            return False
            
        try:
            print(f"   🔗 合并 {len(self.temp_files)} 个临时文件...")
            
            # 🚀 修复：正确的合并策略
            all_datasets = []
            for i, temp_file in enumerate(self.temp_files):
                if os.path.exists(temp_file):
                    temp_dataset = datasets.load_dataset("parquet", data_files=temp_file)["train"]
                    all_datasets.append(temp_dataset)
                    print(f"     文件 {i+1}/{len(self.temp_files)}: {len(temp_dataset)} 样本")
                else:
                    print(f"     ⚠️  临时文件不存在: {temp_file}")
            
            if all_datasets:
                # 合并所有数据集
                final_dataset = datasets.concatenate_datasets(all_datasets)
                final_dataset.to_parquet(self.output_file)
                
                print(f"   ✅ 最终合并完成: {len(final_dataset)} 样本")
                print(f"   📁 输出文件: {self.output_file}")
                
                # 清理临时文件
                self.cleanup()
                return True
            else:
                print(f"   ❌ 没有有效的数据集可合并")
                return False
                
        except Exception as e:
            print(f"   ❌ 合并失败: {e}")
            return False
    
    def cleanup(self):
        """清理临时文件"""
        try:
            import shutil
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            print(f"   🧹 临时文件已清理")
        except Exception as e:
            print(f"   ⚠️  临时文件清理失败: {e}")

def multithreaded_filter_dataset_fixed(input_file: str, 
                                      output_file: str,
                                      min_size: int = 28,
                                      max_size: Optional[int] = None,
                                      max_samples: Optional[int] = None,
                                      batch_size: int = 100,
                                      max_workers: int = 8,
                                      save_frequency: int = 10) -> dict:
    """
    修复保存问题的多线程过滤数据集
    """
    
    print(f"🚀 修复版多线程图像过滤器")
    print(f"输入: {input_file}")
    print(f"输出: {output_file}")
    print(f"线程数: {max_workers}")
    print(f"批次大小: {batch_size}")
    print(f"保存频率: 每{save_frequency}批保存一次")
    print(f"尺寸要求: {min_size}x{min_size} <= 图像 <= {max_size or '∞'}x{max_size or '∞'}")
    
    start_time = time.time()
    
    # 加载数据集
    print("📂 加载数据集...")
    dataset = datasets.load_dataset("parquet", data_files=input_file)["train"]
    total_samples = len(dataset)
    
    if max_samples:
        total_samples = min(total_samples, max_samples)
    
    print(f"📊 总样本数: {total_samples}")
    print(f"📊 预计批次数: {(total_samples + batch_size - 1) // batch_size}")
    
    # 统计信息
    stats = {
        "processed_samples": 0,
        "valid_samples": 0,
        "filtered_samples": 0,
        "total_images": 0,
        "valid_images": 0,
        "invalid_images": 0,
        "batches_processed": 0,
        "saves_performed": 0
    }
    
    # 🚀 修复：使用批量保存器
    batch_saver = BatchSaver(output_file)
    current_batch_samples = []
    batch_count = 0
    
    print("🔄 多线程处理...")
    
    # 分批处理
    for start_idx in tqdm(range(0, total_samples, batch_size), desc="批次进度"):
        end_idx = min(start_idx + batch_size, total_samples)
        
        # 准备当前批次的数据
        images_batch = []
        original_samples = []
        
        for i in range(start_idx, end_idx):
            sample = dataset[i]
            images = sample.get('images', [])
            images_batch.append((i, images))
            original_samples.append(sample)
        
        # 多线程处理当前批次
        batch_start_time = time.time()
        batch_results = process_images_batch_threaded(
            images_batch, min_size, max_size, max_workers
        )
        batch_time = time.time() - batch_start_time
        
        # 处理结果
        for (sample_idx, processed_images, image_stats), original_sample in zip(batch_results, original_samples):
            stats["processed_samples"] += 1
            stats["total_images"] += image_stats['total']
            stats["valid_images"] += image_stats['valid']
            stats["invalid_images"] += image_stats['invalid']
            
            # 如果有有效图像，添加到当前批次
            if len(processed_images) > 0:
                processed_sample = original_sample.copy()
                processed_sample['images'] = processed_images
                current_batch_samples.append(processed_sample)
                stats["valid_samples"] += 1
            else:
                stats["filtered_samples"] += 1
        
        batch_count += 1
        stats["batches_processed"] = batch_count
        
        # 🚀 修复：正确的保存策略
        if batch_count % save_frequency == 0 or end_idx >= total_samples:
            if current_batch_samples:
                print(f"\n💾 保存批次: {len(current_batch_samples)} 样本...")
                
                success = batch_saver.save_batch(current_batch_samples)
                if success:
                    stats["saves_performed"] += 1
                    print(f"   📊 累计进度: {stats['processed_samples']}/{total_samples} 样本")
                    print(f"   📊 有效样本: {stats['valid_samples']}, 过滤样本: {stats['filtered_samples']}")
                    
                    # 🚀 修复：清空当前批次但不影响已保存的数据
                    current_batch_samples = []
                    gc.collect()
                else:
                    print(f"   ❌ 保存失败")
                    break
        
        # 显示批次性能
        samples_in_batch = end_idx - start_idx
        speed = samples_in_batch / batch_time
        print(f"批次 {batch_count}: {samples_in_batch} 样本, {batch_time:.2f}秒, {speed:.1f} 样本/秒")
    
    # 🚀 修复：最终合并所有批次
    print(f"\n🔗 合并所有批次到最终文件...")
    final_success = batch_saver.finalize()
    
    total_time = time.time() - start_time
    
    # 最终统计
    print(f"\n📈 多线程处理完成:")
    print(f"  总样本: {stats['processed_samples']}")
    print(f"  有效样本: {stats['valid_samples']}")
    print(f"  过滤样本: {stats['filtered_samples']}")
    print(f"  样本保留率: {stats['valid_samples']/stats['processed_samples']*100:.1f}%")
    print(f"\n🖼️  图像统计:")
    print(f"  总图像数: {stats['total_images']}")
    print(f"  有效图像: {stats['valid_images']}")
    print(f"  无效图像: {stats['invalid_images']}")
    if stats['total_images'] > 0:
        print(f"  图像保留率: {stats['valid_images']/stats['total_images']*100:.1f}%")
    print(f"\n⚡ 性能统计:")
    print(f"  处理批次: {stats['batches_processed']}")
    print(f"  保存次数: {stats['saves_performed']}")
    print(f"  总耗时: {total_time:.2f}秒")
    print(f"  平均速度: {stats['processed_samples']/total_time:.1f} 样本/秒")
    print(f"  线程加速比: ~{max_workers}x")
    
    if final_success and os.path.exists(output_file):
        size_mb = os.path.getsize(output_file) / (1024*1024)
        print(f"  输出大小: {size_mb:.2f} MB")
        print(f"✅ 所有图像已保存为base64格式")
        print(f"✅ 修复了保存覆盖问题")
    else:
        print(f"❌ 最终文件生成失败")
    
    return stats

def main():
    parser = argparse.ArgumentParser(description="修复版多线程PIL图像过滤器")
    parser.add_argument("--input", required=True, help="输入parquet文件路径")
    parser.add_argument("--output", required=True, help="输出parquet文件路径")
    parser.add_argument("--min_size", type=int, default=28, help="最小图像尺寸")
    parser.add_argument("--max_size", type=int, default=None, help="最大图像尺寸")
    parser.add_argument("--max_samples", type=int, default=None, help="最大处理样本数")
    parser.add_argument("--batch_size", type=int, default=100, help="每批处理样本数")
    parser.add_argument("--max_workers", type=int, default=16, help="最大线程数")
    parser.add_argument("--save_frequency", type=int, default=5, help="多少批保存一次")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    # 自动调整线程数
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    if args.max_workers > cpu_count * 2:
        print(f"⚠️  线程数 {args.max_workers} 可能过多，建议使用 {cpu_count * 2}")
    
    print(f"🖥️  系统信息: {cpu_count} CPU核心")
    
    stats = multithreaded_filter_dataset_fixed(
        input_file=args.input,
        output_file=args.output,
        min_size=args.min_size,
        max_size=args.max_size,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        save_frequency=args.save_frequency
    )
    
    if stats.get("valid_samples", 0) > 0:
        print(f"\n🎉 修复版多线程处理完成！")
        print(f"✅ 保留了 {stats['valid_samples']} 个有效样本")
        print(f"⚡ 使用了 {args.max_workers} 个线程加速处理")
        print(f"🔧 修复了保存覆盖问题")
    else:
        print(f"\n⚠️  没有找到有效样本")

if __name__ == "__main__":
    main()