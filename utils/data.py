# utils/data.py
import os, json

def _read_jsonl(file_path):
    items=[]
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            items.append(json.loads(line))
    return items

def load_codesearch_java(path):
    """
    path 可以是：
      1) 目录：datasets/codesearch/java
         - 优先读取 test_k50.jsonl；否则读取 toy.jsonl
      2) 文件：直接传 datasets/codesearch/java/test_k50.jsonl
    返回 list(dict)：{"query": str, "candidate_codes": [str,...], "gold_index": int}
    """
    if os.path.isfile(path):
        return _read_jsonl(path)
    # 目录模式
    cand = [
        os.path.join(path, "test_k50.jsonl"),
        os.path.join(path, "toy.jsonl"),       # 兼容最小示例
    ]
    for fp in cand:
        print(f"[data] loaded {fp}")
        if os.path.exists(fp):
            return _read_jsonl(fp)
    raise FileNotFoundError(f"Not found any of {cand}")
