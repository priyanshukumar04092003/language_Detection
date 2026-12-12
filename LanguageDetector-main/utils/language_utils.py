"""Language-label normalization helpers."""
from config import LANGUAGE_DISPLAY_NAMES


def display_language_name(name: str | None) -> str:
    """Return a clean display label without changing the model's stored classes."""
    if not name:
        return "Unknown"
    cleaned = " ".join(str(name).strip().split())
    return LANGUAGE_DISPLAY_NAMES.get(cleaned.casefold(), cleaned)


def normalize_language_list(values) -> list[str]:
    """Normalize, deduplicate, and validate a model-provided language list."""
    if not isinstance(values, (list, tuple)):
        values = []
    result = []
    seen = set()
    for value in values:
        if not isinstance(value, str):
            continue
        label = display_language_name(value)
        if label and label.casefold() not in seen:
            result.append(label)
            seen.add(label.casefold())
    return result
