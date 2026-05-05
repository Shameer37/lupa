# rageval — RAG evaluation framework
# Exports: evaluate, compare, generate_dataset
# Imports are deferred so the package is importable at any build stage.


def evaluate(*args, **kwargs):
    from rageval.evaluator import evaluate as _evaluate
    return _evaluate(*args, **kwargs)


def compare(*args, **kwargs):
    from rageval.comparison import compare as _compare
    return _compare(*args, **kwargs)


def generate_dataset(*args, **kwargs):
    from rageval.datasets.generator import generate_dataset as _generate_dataset
    return _generate_dataset(*args, **kwargs)


__all__ = ["evaluate", "compare", "generate_dataset"]
