# Code Simplification (Minimal Framework)
代码检索（CodeSearchNet/Java）

基线：CodeBERT 编码 query/code → 余弦相似度 → MRR/Recall
我们对“代码端”做有损压缩（删 10%–50% token），对比性能-成本曲线

开发规范：
新方法在 simplifiers/<method>/simplify.py 暴露：
def simplify(code: str, ratio: float, **kwargs) -> str
在 simplifiers/__init__.py 用 @register("<name>") 注册，命令行用 --simplifier <name> 调用
评测统一用 experiments/search_with_simplifier.py
结果 CSV/日志放 outputs/
