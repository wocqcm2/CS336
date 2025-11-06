"""
BPE分词器训练模块
实现字节级BPE训练算法
"""

from .pretokenization import parallel_pretokenize

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    训练BPE分词器
    
    参数:
        input_path: 训练文本文件路径
        vocab_size: 最大词汇表大小（包括256字节+合并token+特殊tokens）
        special_tokens: 特殊token列表（如 ["<|endoftext|>"]）
    
    返回:
        vocab: dict[int, bytes] - 词汇表映射 {token_id: token_bytes}
        merges: list[tuple[bytes, bytes]] - 合并列表，按创建顺序
    
    示例:
        vocab, merges = train_bpe(
            "data/train.txt",
            vocab_size=10000,
            special_tokens=["<|endoftext|>"]
        )
    """
    vocab = initialize_vocab(special_tokens)
    merges = []
    pretokenlization_results = parallel_pretokenize(input_path, special_tokens, num_processes=16)
    # 256是初始的byte token数量，bytes保证了至少能够处理UTF8编码的字符,基本所有NLP任务都会使用UTF8编码
    num_merge = vocab_size - len(vocab)

    for _ in range(num_merge):
        pair_counts = count_pairs(pretokenlization_results)
        if not pair_counts:
            break
        best_pair = get_most_frequent_pair(pair_counts)

        merges.append(best_pair)

        new_token = best_pair[0] + best_pair[1]
        new_token_id = len(vocab)
        vocab[new_token_id] = new_token
        
        pretokenlization_results = apply_merge(pretokenlization_results, best_pair)

    return vocab, merges

def initialize_vocab(special_tokens: list[str]) -> dict[int, bytes]:
    """
    初始化词汇表：256个字节 + 特殊tokens
    
    参数:
        special_tokens: 特殊token列表
    
    返回:
        dict[int, bytes]: 初始词汇表
        
    示例:
        vocab = initialize_vocab(["<|endoftext|>"])
        # {0: b'\x00', 1: b'\x01', ..., 255: b'\xff', 256: b'<|endoftext|>'}
    """
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")
    return vocab

def count_pairs(
    pretoken_counts: dict[tuple[bytes, ...], int]
) -> dict[tuple[bytes, bytes], int]:
    """
    统计所有相邻字节对的频率
    
    参数:
        pretoken_counts: 预token频率字典
            例如: {(b'l', b'o', b'w'): 5, (b'n', b'e', b'w'): 3}
    
    返回:
        dict[tuple[bytes, bytes], int]: 字节对频率
            例如: {(b'l', b'o'): 5, (b'o', b'w'): 5, (b'n', b'e'): 3, ...}
    """
    pair_counts = {}
    for token, count in pretoken_counts.items():
        for i in range(len(token) - 1):
            pair = (token[i], token[i+1])
            pair_counts[pair] = pair_counts.get(pair, 0) + count
    
    return dict(pair_counts)  

def count_pairs_incrementally(
    pretoken_counts: dict[tuple[bytes, ...], int]
) -> dict[tuple[bytes, bytes], int]:
    """
    统计所有相邻字节对的频率
    
    参数:
        pretoken_counts: 预token频率字典
            例如: {(b'l', b'o', b'w'): 5, (b'n', b'e', b'w'): 3}
    
    返回:
        dict[tuple[bytes, bytes], int]: 字节对频率
            例如: {(b'l', b'o'): 5, (b'o', b'w'): 5, (b'n', b'e'): 3, ...}
    """
    #普通版本测试通过的化可以尝试优化为增量更新的版本
    pass


def get_most_frequent_pair(
    pair_counts: dict[tuple[bytes, bytes], int]
) -> tuple[bytes, bytes]:
    """
    找到频率最高的字节对（字典序打破平局）
    
    参数:
        pair_counts: 字节对频率字典
    
    返回:
        tuple[bytes, bytes]: 最频繁的字节对
        
    示例:
        pairs = {(b'l', b'o'): 5, (b'e', b's'): 5, (b'n', b'e'): 3}
        result = get_most_frequent_pair(pairs)
        # 返回 (b'l', b'o') - 频率相同时选字典序大的
    """
    choosed_pair = None
    most_frequent = 0
    for pair,count in pair_counts.items():
        if count > most_frequent or (count == most_frequent and pair > choosed_pair):
            most_frequent = count
            choosed_pair = pair
    return choosed_pair


def apply_merge(
    pretoken_counts: dict[tuple[bytes, ...], int],
    merge_pair: tuple[bytes, bytes]
) -> dict[tuple[bytes, ...], int]:
    """
    应用一次合并操作，更新预token字典
    
    参数:
        pretoken_counts: 当前的预token频率字典
        merge_pair: 要合并的字节对 (token1, token2)
    
    返回:
        dict[tuple[bytes, ...], int]: 合并后的预token频率字典
        
    示例:
        输入: {(b'l', b'o', b'w'): 5}, merge_pair=(b'l', b'o')
        输出: {(b'lo', b'w'): 5}
    """
    new_counts = {}
    A, B = merge_pair
    for pretoken, count in pretoken_counts.items():
        new_pretoken = []
        i = 0
        while i < len(pretoken):
            if i < len(pretoken) - 1 and pretoken[i] == A and pretoken[i+1] == B:
                # 找到匹配，合并
                new_pretoken.append(A + B)  # bytes 拼接
                i += 2  # 跳过两个token
            else:   
                new_pretoken.append(pretoken[i])
                i += 1
        
        new_pretoken_tuple = tuple(new_pretoken)
        new_counts[new_pretoken_tuple] = count
    return new_counts