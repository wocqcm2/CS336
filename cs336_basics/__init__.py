import importlib.metadata

__version__ = importlib.metadata.version("cs336_basics")

# 导出主要的类和函数
from .tokenizer import Tokenizer
