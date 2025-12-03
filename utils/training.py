# utils/training.py
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

def load_codebert():
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    mdl = AutoModel.from_pretrained("microsoft/codebert-base")
    return tok, mdl

def load_codet5():
    tok = AutoTokenizer.from_pretrained("Salesforce/codet5-base")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("Salesforce/codet5-base")
    return tok, mdl
