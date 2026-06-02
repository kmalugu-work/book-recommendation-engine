"""
Book Recommendation Engine multi-agent package.

Exports are loaded lazily so running a single module with
`python -m agents.<module>` does not initialise every agent.
"""

_EXPORTS = {
    "classify_intent": ("agents.supervisor", "classify_intent"),
    "retrieve_books": ("agents.retriever", "retrieve_books"),
    "format_context": ("agents.retriever", "format_context"),
    "generate_recommendation": ("agents.specialist", "generate_recommendation"),
    "validate_response": ("agents.validator", "validate_response"),
    "check_accuracy": ("agents.accuracy_checker", "check_accuracy"),
    "format_accuracy_display": ("agents.accuracy_checker", "format_accuracy_display"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    module = __import__(module_name, fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
