#!/usr/bin/env python3
"""
在OpenWebText数据集上训练BPE tokenizer
"""
import time
import os
import psutil
from cs336_basics.bpe_trainer import train_bpe
from cs336_basics.utils import save_vocab, save_merges

# 训练参数
INPUT_PATH = "data/owt_train.txt"
VOCAB_SIZE = 32_000
SPECIAL_TOKENS = ["<|endoftext|>"]

# 输出路径
OUTPUT_DIR = "outputs/openwebtext_bpe"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("开始训练 OpenWebText BPE Tokenizer")
print("=" * 60)
print(f"输入文件: {INPUT_PATH}")

# 检查文件大小
file_size = os.path.getsize(INPUT_PATH)
print(f"文件大小: {file_size / (1024**3):.2f} GB")

print(f"目标词汇表大小: {VOCAB_SIZE}")
print(f"特殊tokens: {SPECIAL_TOKENS}")
print("=" * 60)

# 获取初始内存使用
process = psutil.Process()
initial_memory = process.memory_info().rss / (1024**3)
print(f"\n💾 初始内存使用: {initial_memory:.2f} GB")

# 开始训练
start_time = time.time()
print("\n🚀 训练中...")
print("⏳ 注意：OpenWebText数据集较大，预计需要较长时间...")

vocab, merges = train_bpe(
    input_path=INPUT_PATH,
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS
)

end_time = time.time()
training_time = end_time - start_time

# 获取最终内存使用
final_memory = process.memory_info().rss / (1024**3)
peak_memory = max(initial_memory, final_memory)

print(f"\n✅ 训练完成！")
print(f"⏱️  训练时间: {training_time:.2f} 秒 ({training_time/60:.2f} 分钟, {training_time/3600:.2f} 小时)")
print(f"💾 最终内存使用: {final_memory:.2f} GB")
print(f"💾 峰值内存使用: {peak_memory:.2f} GB")
print(f"📊 最终词汇表大小: {len(vocab)}")
print(f"📊 合并操作数量: {len(merges)}")

# 保存结果
print(f"\n💾 保存结果到 {OUTPUT_DIR}/")
save_vocab(vocab, f"{OUTPUT_DIR}/vocab.json")
save_merges(merges, f"{OUTPUT_DIR}/merges.txt")
print("✅ 保存完成")

# 分析最长token
print("\n" + "=" * 60)
print("📈 词汇表分析")
print("=" * 60)

# 找出最长的token
longest_token_id = None
longest_token_bytes = None
max_length = 0

for token_id, token_bytes in vocab.items():
    if len(token_bytes) > max_length:
        max_length = len(token_bytes)
        longest_token_id = token_id
        longest_token_bytes = token_bytes

print(f"最长token ID: {longest_token_id}")
print(f"最长token 长度: {max_length} bytes")
print(f"最长token (hex): {longest_token_bytes.hex()}")
try:
    decoded = longest_token_bytes.decode('utf-8')
    print(f"最长token (文本): {repr(decoded)}")
    print(f"有意义吗？{len(decoded)} 个字符")
except:
    print(f"最长token (无法解码为UTF-8)")

# 显示一些示例token
print("\n前10个合并的token示例:")
for i in range(min(10, len(merges))):
    merge = merges[i]
    merged = merge[0] + merge[1]
    try:
        text = merged.decode('utf-8')
        print(f"  Merge #{i+1}: {repr(text)} (from {merge[0].hex()} + {merge[1].hex()})")
    except:
        print(f"  Merge #{i+1}: {merged.hex()}")

print("\n最后10个合并的token示例:")
for i in range(max(0, len(merges)-10), len(merges)):
    merge = merges[i]
    merged = merge[0] + merge[1]
    try:
        text = merged.decode('utf-8')
        print(f"  Merge #{i+1}: {repr(text)}")
    except:
        print(f"  Merge #{i+1}: {merged.hex()}")

# 对比分析提示
print("\n" + "=" * 60)
print("📊 对比分析提示")
print("=" * 60)
print("请对比 TinyStories 和 OpenWebText 的训练结果：")
print("1. 词汇表大小差异 (10,000 vs 32,000)")
print("2. 最长token的长度和内容差异")
print("3. 训练时间和内存使用差异")
print("4. 不同数据集产生的token特征差异")

print("\n" + "=" * 60)
print("🎉 训练完成！请查看输出目录获取详细结果")
print("=" * 60)

