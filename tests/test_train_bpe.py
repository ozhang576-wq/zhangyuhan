import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import time
from pathlib import Path

# 从 answers 文件夹导入 Tokenizer
from answers.test_Q5 import Tokenizer

# 自动计算项目路径（适配 pytest 和直接运行）
current_file = Path(__file__)
project_root = current_file.parent.parent  # 项目根目录 = test_Q6.py 的父目录的父目录

# 1. 配置文件路径（基于项目根目录的相对路径）
input_file = project_root / "tests" / "TinyStoriesV2-GPT4-valid.txt"
vocab_path = project_root / "bpe_output" / "bpe_output" / "vocab.pkl"
merges_path = project_root / "bpe_output" / "bpe_output" / "merges.pkl"
reference_vocab_path = project_root / "fixtures" / "train-bpe-reference-vocab.json"
reference_merges_path = project_root / "fixtures" / "train-bpe-reference-merges.txt"

def test_tokenizer_performance():
    # 加载训练好的 tokenizer
    tokenizer = Tokenizer.from_files(
        vocab_path,
        merges_path,
        special_tokens=["<<<<<|endoftext|>"]
    )

    # 随机抽样 10 个文档
    with open(input_file, "r", encoding="utf-8") as f:
        docs = f.readlines()
    docs = docs[:10]

    # 记录吞吐 & 压缩率
    total_bytes = 0
    total_tokens = 0
    start = time.time()

    for doc in docs:
        doc_bytes = doc.encode("utf-8")
        total_bytes += len(doc_bytes)
        
        token_ids = tokenizer.encode(doc)
        total_tokens += len(token_ids)

    # 计算结果
    end = time.time()
    duration = end - start
    throughput = total_tokens / duration
    compression_ratio = total_bytes / (total_tokens * 4)

    # 输出结果
    print(f"处理文档数：{len(docs)}")
    print(f"总字节数：{total_bytes}")
    print(f"总 token 数：{total_tokens}")
    print(f"吞吐（token/秒）：{throughput:.2f}")
    print(f"压缩率：{compression_ratio:.2f}")

    # 断言确保结果合理（pytest 会检查这个断言）
    assert throughput > 0, "吞吐率不能为 0"
    assert compression_ratio > 0, "压缩率不能为 0"

if __name__ == "__main__":
    test_tokenizer_performance()