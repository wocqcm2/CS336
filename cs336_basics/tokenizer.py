"""
BPE Tokenizer 编码和解码模块
实现将文本编码为token IDs，以及将token IDs解码回文本
"""

import regex as re
from typing import Iterable, Iterator
from .utils import load_vocab, load_merges, split_on_special_tokens

# 导入预分词正则表达式（与训练时使用相同的pattern）
BPE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class Tokenizer:
    """
    BPE Tokenizer类
    
    功能：
    1. 将文本编码为token ID序列
    2. 将token ID序列解码为文本
    3. 支持特殊tokens
    4. 支持内存高效的流式编码
    """
    
    def __init__(
        self, 
        vocab: dict[int, bytes], 
        merges: list[tuple[bytes, bytes]], 
        special_tokens: list[str] | None = None
    ):
        """
        构造Tokenizer
        
        参数:
            vocab: 词汇表，映射 token_id -> token_bytes
                例如: {0: b'\x00', 1: b'\x01', ..., 256: b'<|endoftext|>'}
            merges: BPE合并列表，按训练时创建顺序排列
                例如: [(b't', b'h'), (b'th', b'e'), ...]
            special_tokens: 特殊token列表，例如: ['<|endoftext|>']
        
        需要实现的功能:
            1. 保存vocab和merges
            2. 处理special_tokens（如果不在vocab中，需要添加）
            3. 构建反向映射 bytes -> id（用于加速encode）
            4. 可选：构建其他加速数据结构
        """
        # TODO: 实现初始化逻辑
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens else []

        # 何时需要反向映射？
        # 任何时候你需要"反向查找"字典，都应该考虑构建反向映射：
        # 数据量大（>100个元素）
        # 查找频繁（多次查找）
        # 对性能有要求
        self.bytes_to_id = {v: k for k, v in vocab.items()}
        for token in self.special_tokens:
            token_bytes = token.encode('utf-8')
            # 如果不在vocab中，添加进去
            if token_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = token_bytes
                self.bytes_to_id[token_bytes] = new_id
        
    
    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None
    ) -> "Tokenizer":
        """
        从文件加载Tokenizer（类方法）
        
        参数:
            vocab_filepath: 词汇表文件路径（JSON格式）
            merges_filepath: 合并列表文件路径（文本格式）
            special_tokens: 特殊token列表
        
        返回:
            Tokenizer对象
        
        提示:
            1. 使用 load_vocab() 从文件加载vocab
            2. 使用 load_merges() 从文件加载merges
            3. 调用 cls.__init__() 构造并返回对象
        """
        # TODO: 实现从文件加载的逻辑
        from .utils import load_vocab, load_merges
        vocab = load_vocab(vocab_filepath)
        merges = load_merges(merges_filepath)
        #return Tokenizer(vocab, merges, special_tokens) 效果非常类似，但是使用cls更好
        #cls是可以灵活根据类来创建，但是写Tokenizer是硬编码，子类继承或者改类的名字会出错
        return cls(vocab, merges, special_tokens)
    
    def encode(self, text: str) -> list[int]:
        """
        将文本编码为token ID序列
        
        参数:
            text: 输入文本，例如: "Hello <|endoftext|> World"
        
        返回:
            token ID列表，例如: [12, 45, 67, 256, 89, 23]
        
        实现步骤:
            步骤1: 处理特殊tokens
                - 使用 split_on_special_tokens() 分割文本
                - 示例: "Hello <|endoftext|> World" -> ["Hello ", "", " World"]
            
            步骤2: 遍历分割后的每个部分
                - 如果是特殊token，直接查vocab得到ID
                - 如果是普通文本，继续下面的处理
            
            步骤3: 预分词
                - 使用 re.findall(BPE_PATTERN, text) 进行预分词
                - 示例: "Hello " -> ["Hello", " "]
            
            步骤4: 对每个pre-token进行BPE编码
                - 将pre-token转换为bytes列表
                  例如: "Hi" -> [b'H', b'i']
                - 按顺序应用所有merges（调用辅助函数）
                - 将最终的bytes转换为token IDs
        
        提示:
            - 需要实现辅助函数 _encode_pretoken()
            - 特别注意：要按训练时的merge顺序应用！
        """
        #正则技巧， 括号让 re.split() 不仅分割文本，还保留分隔符（特殊tokens）
        ids = []
        #首先处理特殊tokens
        if self.special_tokens:
            # 按长度从长到短排序，让长的特殊token先匹配（避免重叠问题）
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = '(' + '|'.join(re.escape(token) for token in sorted_tokens) + ')'
            parts = re.split(pattern, text)
        else:
            parts = [text]

        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                token_bytes = part.encode('utf-8')
                ids.append(self.bytes_to_id[token_bytes])
            else:
                pretokens = re.findall(BPE_PATTERN, part)
                for pretoken in pretokens:
                    ids.extend(self._encode_pretoken(pretoken))
        return ids

    def _encode_pretoken(self, pretoken: str) -> list[int]:
        """
        编码单个pre-token（辅助函数）
        
        参数:
            pretoken: 单个预分词结果，例如: "Hello"
        
        返回:
            token ID列表
        
        实现步骤:
            1. 将pretoken转换为单字节bytes列表
               例如: "Hi" -> [b'H', b'i']
            
            2. 按顺序应用所有merges
               for merge in self.merges:
                   token_bytes = self._apply_merge(token_bytes, merge)
            
            3. 将bytes转换为IDs
               for byte_token in token_bytes:
                   ids.append(self.bytes_to_id[byte_token])
        """
        # TODO: 实现单个pre-token的编码
        result = []
        token_bytes = [bytes([b]) for b in pretoken.encode('utf-8')]
        #为什么遍历了一次merge词表就好了，因为apply_merge会实时更新token_bytes
        #而且merges是按训练时创建顺序排列的，不会出现顺序错乱的问题
        for pairs in self.merges:
            token_bytes = self._apply_merge(token_bytes, pairs)
        for byte_token in token_bytes:
            result.append(self.bytes_to_id[byte_token])
        return result
    
    def _apply_merge(
        self, 
        token: list[bytes], 
        merge_pair: tuple[bytes, bytes]
    ) -> list[bytes]:
        """
        对token应用一次merge操作（辅助函数）
        
        参数:
            token: 当前的bytes列表，例如: [b't', b'h', b'e']
            merge_pair: 要合并的字节对，例如: (b't', b'h')
        
        返回:
            合并后的bytes列表，例如: [b'th', b'e']
        
        实现逻辑:
            遍历token，找到相邻的pair，如果匹配merge_pair就合并
            
            伪代码:
            result = []
            i = 0
            while i < len(token):
                if i < len(token) - 1 and token[i] == A and token[i+1] == B:
                    result.append(A + B)  # 合并
                    i += 2
                else:
                    result.append(token[i])
                    i += 1
            return result
        
        注意:
            - 这个函数类似训练时的apply_merge，但是操作对象不同
            - 训练时：操作的是 dict[tuple[bytes,...], int]
            - 编码时：操作的是 list[bytes]
        """
        # TODO: 实现单次merge应用
        A, B = merge_pair
        result = []
        #使用 while 而不是 for, while 可以更灵活地控制索引
        #python中的for是不能控制循环变量的
        #Python 的 for 是迭代器循环
        #Java 的 for 是计数器循环
        i = 0
        while i < len(token):
            if i < len(token) - 1 and token[i] == A and token[i+1] == B:
                result.append(A + B)
                i += 2
            else:
                result.append(token[i])
                i += 1
        return result

    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        内存高效的流式编码（生成器）
        
        参数:
            iterable: 字符串可迭代对象，例如文件句柄
                with open('file.txt', 'r') as f:
                    for token_id in tokenizer.encode_iterable(f):
                        ...
        
        返回:
            token ID生成器（逐个yield，不会一次性加载到内存）
        
        实现逻辑:
            for chunk in iterable:
                for token_id in self.encode(chunk):
                    yield token_id
        
        为什么需要这个:
            - 大文件可能有几GB，无法一次性加载到内存
            - 使用生成器可以边读边处理，内存消耗恒定
        """
        ## ===== 生成器函数：逐个yield结果 =====
        for chunk in iterable:
            for token_id in self.encode(chunk):
                # 每次yield一个值，然后暂停
                yield token_id
    
    def decode(self, ids: list[int]) -> str:
        """
        将token ID序列解码为文本
        
        参数:
            ids: token ID列表，例如: [9, 7, 1, 5, 10, 3]
        
        返回:
            解码后的文本，例如: "the cat ate"
        
        实现步骤:
            1. 遍历每个ID，从vocab中查找对应的bytes
               例如: 9 -> b'the', 7 -> b' c', ...
            
            2. 拼接所有bytes
               例如: b'the' + b' c' + b'a' + ... = b'the cat ate'
            
            3. 解码为UTF-8字符串
               使用 bytes.decode('utf-8', errors='replace')
               - errors='replace' 会将无效字节替换为 � (U+FFFD)
        
        注意:
            - decode比encode简单很多！
            - 需要处理无效ID的情况（ID不在vocab中）
        """
        result = []
        for id in ids:
            result.append(self.vocab[id])
        result_bytes = b''.join(result)
        final_string = result_bytes.decode('utf-8', errors='replace')
        return final_string


    
    def __repr__(self) -> str:
        """字符串表示（可选，用于调试）"""
        return (f"Tokenizer(vocab_size={len(self.vocab)}, "
                f"num_merges={len(self.merges)}, "
                f"special_tokens={self.special_tokens})")

