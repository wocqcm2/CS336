#!/usr/bin/env python3
"""
在TinyStories数据集上训练BPE tokenizer
"""
import time
import os
from cs336_basics.bpe_trainer import train_bpe
from cs336_basics.utils import save_vocab, save_merges

# 训练参数
# 改用 validation set（更小，更快）
INPUT_PATH = "data/TinyStoriesV2-GPT4-valid.txt"
VOCAB_SIZE = 10_000
SPECIAL_TOKENS = ["<|endoftext|>"]

# 输出路径
OUTPUT_DIR = "outputs/tinystories_bpe"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("开始训练 TinyStories BPE Tokenizer (Validation Set)")
print("=" * 60)
print(f"输入文件: {INPUT_PATH}")
print(f"数据集: TinyStories Validation (~20MB)")
print(f"注意: 使用较小的数据集以加快训练和编码速度")
print(f"目标词汇表大小: {VOCAB_SIZE}")
print(f"特殊tokens: {SPECIAL_TOKENS}")
print("=" * 60)

# 开始训练
start_time = time.time()
print("\n🚀 训练中...")

vocab, merges = train_bpe(
    input_path=INPUT_PATH,
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS
)

end_time = time.time()
training_time = end_time - start_time

print(f"✅ 训练完成！")
print(f"⏱️  训练时间: {training_time:.2f} 秒 ({training_time/60:.2f} 分钟)")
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

print("\n" + "=" * 60)
print("🎉 训练完成！请查看输出目录获取详细结果")
print("=" * 60)
