# experiments/search_baseline.py
import argparse, time
import torch, numpy as np
from tqdm import tqdm
from utils.training import load_codebert
from utils.data import load_codesearch_java
from utils.metrics import mrr_at_k, recall_at_k
from torch.amp import autocast_mode

@torch.no_grad()
def encode_cls_batch(model, tok, texts, max_len=256, bs=64, fp16=False):
    vecs = []
    for i in range(0, len(texts), bs):
        batch_texts = texts[i:i+bs]
        toks = tok(batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        toks = {k: v.to(model.device) for k, v in toks.items()}
        if fp16 and model.device.type == "cuda":
            with torch.amp.autocast("cuda"):
                out = model(**toks).last_hidden_state[:,0,:]
        else:
            out = model(**toks).last_hidden_state[:,0,:]
        vecs.append(out.float().cpu())
    return torch.cat(vecs, dim=0).numpy()  # (N, H)

@torch.no_grad()
def encode_one(model, tok, text, max_len=256, fp16=False):
    toks = tok(text, truncation=True, max_length=max_len, return_tensors="pt")
    toks = {k: v.to(model.device) for k, v in toks.items()}
    if fp16 and model.device.type == "cuda":
        with torch.amp.autocast("cuda"):
            out = model(**toks).last_hidden_state[:,0,:]
    else:
        out = model(**toks).last_hidden_state[:,0,:]
    return out.float().squeeze(0).cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/codesearch/java")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=1000, help="只评估前 N 条，0=全量")
    ap.add_argument("--fp16", action="store_true", help="CUDA 上启用半精度")
    args = ap.parse_args()

    tok, enc = load_codebert(); enc.eval()
    if torch.cuda.is_available(): enc.cuda()

    data = load_codesearch_java(args.data)
    if args.limit and args.limit < len(data):
        data = data[:args.limit]

    ranks = []
    t0 = time.time()
    for ex in tqdm(data, desc=f"baseline(bs={args.batch_size},fp16={args.fp16})", dynamic_ncols=True):
        q_vec = encode_one(enc, tok, ex["query"], args.max_len, args.fp16)
        code_vecs = encode_cls_batch(enc, tok, ex["candidate_codes"],
                                     max_len=args.max_len, bs=args.batch_size, fp16=args.fp16)
        sims = code_vecs @ q_vec / (np.linalg.norm(code_vecs,axis=1)*np.linalg.norm(q_vec)+1e-9)
        rank = int(np.argsort(-sims).tolist().index(ex["gold_index"])) + 1
        ranks.append(rank)

    print({
        "N": len(ranks),
        "MRR@10": mrr_at_k(ranks, 10),
        "Recall@10": recall_at_k(ranks, 10),
        "sec": round(time.time()-t0, 2)
    })

if __name__ == "__main__":
    main()
