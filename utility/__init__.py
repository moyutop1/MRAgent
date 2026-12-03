__all__ = ["SetUtilityModel", "UnifiedUtilityEvaluator", "get_utility_evaluator"]


def __getattr__(name):
    if name == "SetUtilityModel":
        from utility.model import SetUtilityModel

        return SetUtilityModel
    if name in {"UnifiedUtilityEvaluator", "get_utility_evaluator"}:
        from utility.evaluator import UnifiedUtilityEvaluator, get_utility_evaluator

        return {
            "UnifiedUtilityEvaluator": UnifiedUtilityEvaluator,
            "get_utility_evaluator": get_utility_evaluator,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
