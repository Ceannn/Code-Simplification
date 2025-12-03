# simplifiers/__init__.py
class Simplifier:
    name = "base"
    def simplify(self, code: str, ratio: float, **kwargs) -> str:
        return code  # 默认 no-op

# 注册工厂
REGISTRY = {}
def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco

def get_simplifier(name):
    return REGISTRY[name]()
