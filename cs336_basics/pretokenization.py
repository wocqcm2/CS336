import os
from typing import BinaryIO
import multiprocessing as mp
import regex as re
from .utils import split_on_special_tokens

BPE_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


# ## Usage
# with open(..., "rb") as f:
#     num_processes = 4
#     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

#     # The following is a serial implementation, but you can parallelize this
#     # by sending each start/end pair to a set of processes.
#     for start, end in zip(boundaries[:-1], boundaries[1:]):
#         f.seek(start)
#         chunk = f.read(end - start).decode("utf-8", errors="ignore")
#         # Run pre-tokenization on your chunk and store the counts for each pre-token

def pretokenize_chunk(
    file_path: str,
    start: int,
    end: int,
    special_tokens: list[str]
) -> dict[tuple[bytes, ...], int]:
    """处理单个chunk的预分词
    
    参数:
        file_path: 文件路径
        start: 块的起始位置（字节偏移）
        end: 块的结束位置（字节偏移）
        special_tokens: 特殊token列表
    
    返回:
        dict[tuple[bytes, ...], int]: 预token频率字典
    """
    
    # TODO: 实现逻辑
    # 1. 读取文件块
    # 2. 解码为文本
    # 3. 移除特殊token并分割
    # 4. 预分词
    # 5. 统计频率
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end-start)
        
    chunk_text = chunk.decode("utf-8", errors="ignore")
    chunk_text = split_on_special_tokens(chunk_text, special_tokens)

    results = {}
    for text in chunk_text:
        tokens = re.findall(BPE_PATTERN, text)
        for token in tokens:
            token_bytes = tuple(bytes([b]) for b in token.encode("utf-8"))
            results[token_bytes] = results.get(token_bytes, 0) + 1
    return results


def parallel_pretokenize(
    file_path: str, 
    special_tokens: list[str], 
    num_processes: int = 4
) -> dict[tuple[bytes, ...], int]:
    """并行化预分词的主函数"""
    # "在我们的测试data中 split_token为<|endoftext|> 所以直接写死。 切换数据集可能会出现问题"
    split_token = '<|endoftext|>'
    split_token_bytes = split_token.encode('utf-8')
    with open(file_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_processes, split_token_bytes)
    # "准备每个任务的参数"
    tasks = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        tasks.append((file_path, start, end, special_tokens)) 

    # "使用starmap来处理tasks自动解包参数"
    with mp.Pool(num_processes) as pool:
        results = pool.starmap(pretokenize_chunk, tasks)  

    merged_results = {}
    for result in results:
        for token, count in result.items():
            merged_results[token] = merged_results.get(token, 0) + count
    return merged_results