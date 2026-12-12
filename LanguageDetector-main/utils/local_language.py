"""Offline 176-language identification using the fastText language model."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import fasttext
import pycountry
from lingua import Language, LanguageDetectorBuilder

from config import FASTTEXT_MODEL_PATH
from utils.language_utils import display_language_name


LANGUAGE_NAME_OVERRIDES = {
    "el": "Greek",
    "nb": "Norwegian Bokmal",
    "nn": "Norwegian Nynorsk",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
}


@lru_cache(maxsize=1)
def _get_model():
    model_path = Path(FASTTEXT_MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(f"fastText language model not found: {model_path}")
    return fasttext.load_model(str(model_path))


@lru_cache(maxsize=1)
def _get_cjk_detector():
    return LanguageDetectorBuilder.from_languages(
        Language.CHINESE,
        Language.JAPANESE,
    ).with_preloaded_language_models().build()


def _language_name(code: str) -> str:
    if code in LANGUAGE_NAME_OVERRIDES:
        return LANGUAGE_NAME_OVERRIDES[code]
    language = pycountry.languages.get(alpha_2=code) or pycountry.languages.get(alpha_3=code)
    return display_language_name(language.name if language else code.upper())


def detect_language_locally(text: str) -> dict[str, Any]:
    """Return ranked language candidates and fastText confidence scores."""
    normalized_text = " ".join(text.split())
    if not normalized_text:
        return {
            "success": False,
            "language": "Unknown",
            "confidence": 0.0,
            "margin": 0.0,
            "top_predictions": [],
        }

    # Use fastText's native prediction method to avoid its NumPy 2 wrapper issue.
    raw_predictions = _get_model().f.predict(normalized_text, 3, 0.0, "replace")
    predictions = [
        {
            "language": _language_name(label.removeprefix("__label__")),
            "confidence": float(score),
        }
        for score, label in raw_predictions
    ]
    codes = [label.removeprefix("__label__") for _, label in raw_predictions]
    if (
        len(predictions) > 1
        and set(codes[:2]) == {"ja", "zh"}
        and predictions[0]["confidence"] < 0.90
    ):
        cjk_scores = {
            value.language.name: float(value.value)
            for value in _get_cjk_detector().compute_language_confidence_values(normalized_text)
        }
        fasttext_scores = dict(zip(codes, (float(score) for score, _ in raw_predictions)))
        predictions = [
            {
                "language": _language_name(code),
                "confidence": (
                    0.15 * fasttext_scores.get(code, 0.0)
                    + 0.85 * cjk_scores.get(name.upper(), 0.0)
                ),
            }
            for code, name in (("zh", "Chinese"), ("ja", "Japanese"))
        ]
        predictions.sort(key=lambda item: item["confidence"], reverse=True)
    if not predictions:
        return {
            "success": False,
            "language": "Unknown",
            "confidence": 0.0,
            "margin": 0.0,
            "top_predictions": [],
        }

    best = predictions[0]
    second_confidence = predictions[1]["confidence"] if len(predictions) > 1 else 0.0
    return {
        "success": True,
        "language": best["language"],
        "confidence": best["confidence"],
        "margin": best["confidence"] - second_confidence,
        "top_predictions": predictions,
    }