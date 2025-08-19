import datasets

# 检查你的数据
ds = datasets.load_dataset('parquet', data_files='/home/ma-user/work/haozhe/yiming/data/RL_1image/difficulty_3/train.parquet')
print("数据集字段:", ds['train'][0].keys())
print("第一个样本:", ds['train'][0])

# 特别检查是否有 "images" 字段
if 'images' in ds['train'][0]:
    print("❌ 错误: 数据中仍然包含 'images' 字段")
elif 'image' in ds['train'][0]:
    print("✅ 正确: 数据中包含 'image' 字段")
else:
    print("❓ 数据中没有图像字段")