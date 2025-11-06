#!/usr/bin/env python3
"""
TinyStories Tokenizer 实验脚本
只完成 TinyStories 相关的实验
"""

import time
import random
import numpy as np
from pathlib import Path
from cs336_basics.tokenizer import Tokenizer

# 路径配置
TINYSTORIES_TRAIN = "data/TinyStoriesV2-GPT4-train.txt"
TINYSTORIES_VALID = "data/TinyStoriesV2-GPT4-valid.txt"
TINYSTORIES_TOKENIZER_DIR = "outputs/tinystories_bpe"

print("=" * 80)
print("TinyStories Tokenizer 实验")
print("=" * 80)

# ============================================================================
# 加载 tokenizer
# ============================================================================
print("\n加载 TinyStories tokenizer...")
tokenizer = Tokenizer.from_files(
    f"{TINYSTORIES_TOKENIZER_DIR}/vocab.json",
    f"{TINYSTORIES_TOKENIZER_DIR}/merges.txt",
    special_tokens=["<|endoftext|>"]
)
print(f"✅ 加载完成")
print(f"   Vocab size: {len(tokenizer.vocab)}")
print(f"   Merges count: {len(tokenizer.merges)}")
print(f"   Special tokens: {tokenizer.special_tokens}")

# ============================================================================
# 实验 (a): 压缩率测试
# ============================================================================
print("\n" + "=" * 80)
print("实验 (a): 计算 TinyStories tokenizer 的压缩率")
print("=" * 80)

def sample_documents(filepath, num_samples=10, separator="<|endoftext|>"):
    """从文件中随机采样文档"""
    print(f"从 {filepath} 采样文档...")
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    documents = content.split(separator)
    documents = [doc.strip() for doc in documents if doc.strip()]
    
    if len(documents) > num_samples:
        sampled = random.sample(documents, num_samples)
    else:
        sampled = documents[:num_samples]
    
    print(f"✅ 采样了 {len(sampled)} 个文档")
    return sampled

def calculate_compression_ratio(texts, tokenizer):
    """计算压缩率 (bytes/token)"""
    total_bytes = 0
    total_tokens = 0
    
    for text in texts:
        text_bytes = len(text.encode('utf-8'))
        token_ids = tokenizer.encode(text)
        
        total_bytes += text_bytes
        total_tokens += len(token_ids)
    
    if total_tokens == 0:
        return 0
    
    return total_bytes / total_tokens

# 采样文档
print("\n采样 TinyStories 文档...")
tinystories_samples = sample_documents(TINYSTORIES_TRAIN, 10)

# 显示一些样本信息
print("\n样本示例（前2个文档的开头）:")
for i, doc in enumerate(tinystories_samples[:2]):
    preview = doc[:100].replace('\n', ' ')
    print(f"  文档 {i+1}: {preview}...")

# 计算压缩率
print("\n计算压缩率...")
compression_ratio = calculate_compression_ratio(tinystories_samples, tokenizer)

# 详细统计
total_bytes = sum(len(text.encode('utf-8')) for text in tinystories_samples)
total_tokens = sum(len(tokenizer.encode(text)) for text in tinystories_samples)

print(f"\n统计信息:")
print(f"  总字节数: {total_bytes:,}")
print(f"  总token数: {total_tokens:,}")
print(f"  压缩率: {compression_ratio:.3f} bytes/token")

print("\n" + "=" * 60)
print("📝 实验 (a) 答案:")
print(f"TinyStories tokenizer (10K vocab) 在 TinyStories 数据集上的")
print(f"压缩率为 {compression_ratio:.3f} bytes/token。")
print("=" * 60)

# ============================================================================
# 实验 (c): 吞吐量测试
# ============================================================================
print("\n" + "=" * 80)
print("实验 (c): 估算 tokenizer 吞吐量")
print("=" * 80)

# 准备测试数据 - 使用更多文档获得准确的吞吐量测试
# 如果样本不够，就重复使用
test_docs = tinystories_samples * 10  # 重复10次，得到约100个文档
test_text = "\n".join(test_docs)
test_bytes = len(test_text.encode('utf-8'))

print(f"\n测试配置:")
print(f"  测试数据: {len(test_docs)} 个文档")
print(f"  数据大小: {test_bytes:,} bytes ({test_bytes / 1024:.2f} KB = {test_bytes / (1024**2):.2f} MB)")

# 预热
print("\n预热（避免首次运行的缓存影响）...")
_ = tokenizer.encode(test_text)

# 测试编码速度
num_runs = 10
times = []

print(f"\n运行 {num_runs} 次测试...")
for i in range(num_runs):
    start = time.time()
    _ = tokenizer.encode(test_text)
    elapsed = time.time() - start
    times.append(elapsed)
    print(f"  第 {i+1:2d} 次: {elapsed:.4f} 秒 ({test_bytes/elapsed/1024:.2f} KB/s)")

# 统计
avg_time = sum(times) / len(times)
min_time = min(times)
max_time = max(times)
throughput = test_bytes / avg_time

print(f"\n性能统计:")
print(f"  平均时间: {avg_time:.4f} 秒")
print(f"  最快时间: {min_time:.4f} 秒")
print(f"  最慢时间: {max_time:.4f} 秒")
print(f"  平均吞吐量: {throughput / (1024**2):.2f} MB/s")

# 估算处理大数据集的时间
pile_size_gb = 825
pile_size_bytes = pile_size_gb * (1024**3)
estimated_time_seconds = pile_size_bytes / throughput
estimated_time_hours = estimated_time_seconds / 3600
estimated_time_days = estimated_time_hours / 24

print(f"\n估算处理 Pile 数据集 (825GB):")
print(f"  预计时间: {estimated_time_seconds:,.0f} 秒")
print(f"           = {estimated_time_hours:.1f} 小时")
print(f"           = {estimated_time_days:.2f} 天")

print("\n" + "=" * 60)
print("📝 实验 (c) 答案:")
print(f"Tokenizer 的平均吞吐量约为 {throughput / (1024**2):.2f} MB/s，")
print(f"处理 825GB 的 Pile 数据集预计需要约 {estimated_time_hours:.1f} 小时")
print(f"（约 {estimated_time_days:.2f} 天）。")
print("=" * 60)

# ============================================================================
# 实验 (d): 编码完整数据集
# ============================================================================
print("\n" + "=" * 80)
print("实验 (d): 编码完整 TinyStories 数据集并保存")
print("=" * 80)

def encode_and_save_dataset(tokenizer, input_path, output_path, dataset_name):
    """编码数据集并保存为 numpy array"""
    print(f"\n处理 {dataset_name}...")
    
    # 读取文件
    print(f"  读取文件: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    file_size_mb = len(text.encode('utf-8')) / (1024**2)
    print(f"  文件大小: {file_size_mb:.2f} MB")
    
    # 编码
    print(f"  开始编码...")
    start = time.time()
    token_ids = tokenizer.encode(text)
    elapsed = time.time() - start
    
    print(f"  ✅ 编码完成!")
    print(f"     Token数: {len(token_ids):,}")
    print(f"     用时: {elapsed:.2f} 秒")
    print(f"     速度: {file_size_mb/elapsed:.2f} MB/s")
    
    # 转换为 uint16
    token_ids_array = np.array(token_ids, dtype=np.uint16)
    
    # 检查是否有超出 uint16 范围的值
    max_token_id = token_ids_array.max()
    if max_token_id > 65535:
        print(f"  ⚠️  警告: 最大token ID ({max_token_id}) 超出 uint16 范围!")
    
    # 保存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, token_ids_array)
    
    saved_size_mb = output_path.stat().st_size / (1024**2)
    
    print(f"  ✅ 已保存!")
    print(f"     保存路径: {output_path}")
    print(f"     数组形状: {token_ids_array.shape}")
    print(f"     数据类型: {token_ids_array.dtype}")
    print(f"     最大token ID: {max_token_id}")
    print(f"     文件大小: {saved_size_mb:.2f} MB")
    print(f"     压缩率: {file_size_mb / saved_size_mb:.2f}x")
    
    return token_ids_array

# 创建输出目录
output_dir = Path("outputs/tokenized_datasets")

# 先编码验证集（小很多，更快）
print("\n" + "-" * 80)
ts_valid_tokens = encode_and_save_dataset(
    tokenizer,
    TINYSTORIES_VALID,
    output_dir / "tinystories_valid.npy",
    "TinyStories Validation Set"
)

# 编码训练集（很慢！可能需要几小时）
print("\n" + "-" * 80)
print("⚠️  警告：训练集很大，编码可能需要几个小时！")
print("   如果时间紧迫，可以 Ctrl+C 跳过，只使用 validation set。")
print()
user_input = input("是否继续编码训练集？ (y/n): ")

if user_input.lower() == 'y':
    ts_train_tokens = encode_and_save_dataset(
        tokenizer,
        TINYSTORIES_TRAIN,
        output_dir / "tinystories_train.npy",
        "TinyStories Training Set"
    )
else:
    print("⏭️  跳过训练集编码")
    ts_train_tokens = None

# ============================================================================
# 为什么用 uint16？
# ============================================================================
print("\n" + "=" * 80)
print("为什么使用 uint16？")
print("=" * 80)

vocab_size = len(tokenizer.vocab)
max_token_id = ts_train_tokens.max()

print(f"\n词汇表信息:")
print(f"  Vocab size: {vocab_size:,}")
print(f"  实际最大token ID: {max_token_id:,}")

print(f"\n不同数据类型的范围:")
print(f"  uint8:  0 到 {2**8 - 1:,} (255)")
print(f"  uint16: 0 到 {2**16 - 1:,} (65,535)")
print(f"  uint32: 0 到 {2**32 - 1:,} (4,294,967,295)")

print(f"\n分析:")
if vocab_size <= 256:
    print(f"  ✅ uint8 足够（vocab size = {vocab_size} ≤ 255）")
elif vocab_size <= 65536:
    print(f"  ✅ uint16 足够（vocab size = {vocab_size:,} ≤ 65,535）")
    print(f"  ❌ uint8 太小（vocab size = {vocab_size:,} > 255）")
else:
    print(f"  ✅ 需要 uint32（vocab size = {vocab_size:,} > 65,535）")

# 空间对比（使用 validation set 的数据）
valid_size_uint16 = ts_valid_tokens.nbytes / (1024**2)
valid_size_uint32 = len(ts_valid_tokens) * 4 / (1024**2)
valid_size_uint8 = len(ts_valid_tokens) * 1 / (1024**2)

print(f"\n空间使用对比 (TinyStories Validation):")
print(f"  uint8:  {valid_size_uint8:.2f} MB")
print(f"  uint16: {valid_size_uint16:.2f} MB")
print(f"  uint32: {valid_size_uint32:.2f} MB")

if vocab_size <= 256:
    print(f"\n  选择 uint8 可以节省 {valid_size_uint16 - valid_size_uint8:.2f} MB")
else:
    savings = valid_size_uint32 - valid_size_uint16
    savings_pct = (1 - valid_size_uint16/valid_size_uint32) * 100
    print(f"\n  选择 uint16 相比 uint32:")
    print(f"    节省: {savings:.2f} MB ({savings_pct:.1f}%)")

print("\n" + "=" * 60)
print("📝 实验 (d) 答案:")
print(f"uint16 是合适的选择，因为它可以表示 0-65,535 的值，")
print(f"足够容纳 TinyStories 的 10K 词汇表 ({vocab_size:,} tokens)，")
print(f"同时比 uint32 节省 50% 的存储空间。")
print("=" * 60)

# ============================================================================
# 总结
# ============================================================================
print("\n" + "=" * 80)
print("✅ 实验完成总结")
print("=" * 80)

print(f"\n生成的文件:")
print(f"  📁 {output_dir}/tinystories_train.npy")
print(f"     - 大小: {train_size_uint16:.2f} MB")
print(f"     - Tokens: {len(ts_train_tokens):,}")
print(f"\n  📁 {output_dir}/tinystories_valid.npy")
valid_size = ts_valid_tokens.nbytes / (1024**2)
print(f"     - 大小: {valid_size:.2f} MB")
print(f"     - Tokens: {len(ts_valid_tokens):,}")

print(f"\n实验结果:")
print(f"  (a) 压缩率: {compression_ratio:.3f} bytes/token")
print(f"  (c) 吞吐量: {throughput / (1024**2):.2f} MB/s")
print(f"  (d) 数据类型: uint16 (节省 50% 空间)")

print(f"\n💡 提示:")
print(f"  - 这些 .npy 文件将用于后续的语言模型训练")
print(f"  - 可以使用 np.load('path/to/file.npy') 加载")

print("\n" + "=" * 80)
print("🎉 所有 TinyStories 实验完成！")
print("=" * 80)

