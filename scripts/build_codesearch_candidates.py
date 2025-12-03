import json, os, argparse, random, tqdm

# 尝试从不同字段拿 query/code（不同版本命名不完全一致）
def get_query(obj):
    return obj.get("docstring") or obj.get("docstring_plain") or obj.get("question") or obj.get("func_documentation") or ""

def get_code(obj):
    return obj.get("code") or obj.get("function") or obj.get("original_string") or ""

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="raw/{train,valid,test}.jsonl")
    ap.add_argument("--out", required=True, help="输出文件路径，如 java/test_k50.jsonl")
    ap.add_argument("--k", type=int, default=50, help="候选集大小（含1个正例 + k-1个负例）")
    ap.add_argument("--max_samples", type=int, default=0, help="仅取前N条(0=全量)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    # 先读一遍，收集所有 code 作为负采样池；同时保留 (query, pos_code)
    pairs = []
    pool_codes = []
    for i, obj in enumerate(read_jsonl(args.inp)):
        q = get_query(obj)
        c = get_code(obj)
        if not q or not c:
            continue
        pairs.append((q, c))
        pool_codes.append(c)
        if args.max_samples and len(pairs) >= args.max_samples:
            break

    assert len(pairs) > 0, "没有读到有效样本，请检查字段名（docstring/code）是否匹配。"

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_f = open(args.out, "w", encoding="utf-8")

    for q, pos in tqdm.tqdm(pairs, desc=f"build k={args.k}"):
        # 负采样：从池子里随机取 k-1 个不等于正例的 code
        negs = []
        while len(negs) < max(args.k - 1, 0):
            cand = random.choice(pool_codes)
            if cand != pos:
                negs.append(cand)
        # 正例放在第一个，gold_index=0
        item = {
            "query": q,
            "candidate_codes": [pos] + negs,
            "gold_index": 0
        }
        out_f.write(json.dumps(item, ensure_ascii=False) + "\n")

    out_f.close()
    print(f"Done. Wrote {args.out}")

if __name__ == "__main__":
    main()
