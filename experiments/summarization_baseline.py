    # experiments/summarization_baseline.py
import torch, numpy as np
from utils.training import load_codet5
from utils.data import load_codesum_java
from tqdm import tqdm
import evaluate

@torch.no_grad()
def generate_sum(model, tok, code_text, in_len=512, out_len=128):
    ins = tok(code_text, truncation=True, max_length=in_len, return_tensors="pt").to(model.device)
    ids = model.generate(**ins, max_length=out_len)
    return tok.decode(ids[0], skip_special_tokens=True)

def eval_codesum(model, tok, dataset):
    rouge = evaluate.load("rouge"); bleu = evaluate.load("sacrebleu")
    refs=[]; hyps=[]
    for ex in tqdm(dataset, desc="eval_sum"):
        hyp = generate_sum(model, tok, ex["code"])
        hyps.append(hyp); refs.append(ex["summary"])
    rouge_out = rouge.compute(predictions=hyps, references=refs)
    bleu_out  = bleu.compute(predictions=hyps, references=[[r] for r in refs])
    return {"ROUGE-L": rouge_out["rougeL"], "BLEU": bleu_out["score"], "N": len(dataset)}

def main():
    tok, mdl = load_codet5(); mdl.eval().cuda()
    data = load_codesum_java("datasets/codesummarization/java/test")
    print(eval_codesum(mdl, tok, data))
if __name__ == "__main__": main()
