import regex as re
import json
from typing import Iterator, Iterable


# 正则表达式模式
BPE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def save_vocab(vocab: dict[int, bytes], filepath: str) -> None:
    """保存词汇表到文件"""
    vocab_json = { str(item) : value.hex() for item, value in vocab.items()}
    with open(filepath,"w",encoding="utf-8") as f:
        json.dump(vocab_json,f,indent=2)
    
def load_vocab(filepath: str) -> dict[int, bytes]:
    """从文件加载词汇表"""
    with open(filepath,"r",encoding="utf-8") as f:
        vocab_json = json.load(f)
    vocab = { int(item) : bytes.fromhex(value) for item, value in vocab_json.items()}
    return vocab

def save_merges(merges: list[tuple[bytes, bytes]], filepath: str) -> None:
    """保存合并列表到文件"""
    with open(filepath, "w", encoding="utf-8") as f:
        for token1, token2 in merges:
            f.write(f"{token1.hex()} {token2.hex()}\n")

def load_merges(filepath: str) -> list[tuple[bytes, bytes]]:
    """从文件加载合并列表"""
    merges = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            token1_hex, token2_hex = line.strip().split()
            merges.append((bytes.fromhex(token1_hex), bytes.fromhex(token2_hex)))
    return merges

def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """在特殊token处分割文本"""
    if not special_tokens:  # 添加边界检查
        return [text]
    pattern = "|".join ( re.escape(token) for token in special_tokens)
    parts = re.split(pattern, text)
    return [part for part in parts if part]


