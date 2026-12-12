"""Offline multilingual detection with an optional legacy RNN comparison."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_MAX_SEQUENCE_LENGTH,
    MODEL_PATH,
    SHORT_TEXT_CHARACTER_THRESHOLD,
    TOKENIZER_PATH,
)
from utils.decision import get_uncertainty_reasons
from utils.language_utils import display_language_name
from utils.local_language import detect_language_locally
from utils.text_validation import validate_input_text


@dataclass
class ModelArtifacts:
    model: Any
    tokenizer: Any
    label_encoder: Any
    max_length: int
    class_names: list[str]


def load_model_artifacts(
    model_path: str | Path = MODEL_PATH,
    tokenizer_path: str | Path = TOKENIZER_PATH,
) -> ModelArtifacts:
    """Load the supplied model and pickle. Does not train or modify either file."""
    from tensorflow.keras.models import load_model

    model_file = Path(model_path)
    tokenizer_file = Path(tokenizer_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_file}")
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"Tokenizer/label encoder not found: {tokenizer_file}")

    # compile=False avoids needing the original optimizer/loss setup for inference.
    model = load_model(str(model_file), compile=False)
    with tokenizer_file.open("rb") as handle:
        tokenizer, label_encoder = pickle.load(handle)

    input_shape = model.input_shape
    sequence_length = input_shape[-1] if isinstance(input_shape, tuple) else None
    max_length = int(sequence_length or DEFAULT_MAX_SEQUENCE_LENGTH)
    class_names = [str(name) for name in label_encoder.classes_]

    output_shape = model.output_shape
    output_count = int(output_shape[-1])
    if output_count != len(class_names):
        raise RuntimeError(
            "Model output count does not match label encoder classes: "
            f"model={output_count}, labels={len(class_names)}."
        )

    return ModelArtifacts(
        model=model,
        tokenizer=tokenizer,
        label_encoder=label_encoder,
        max_length=max_length,
        class_names=class_names,
    )


def predict_with_rnn(text: str, artifacts: ModelArtifacts) -> dict[str, Any]:
    """Run RNN inference using the exact input sequence length stored in the model."""
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    sequences = artifacts.tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        sequences,
        maxlen=artifacts.max_length,
        padding="pre",
        truncating="pre",
        dtype="int32",
    )
    probabilities = np.asarray(artifacts.model.predict(padded, verbose=0)[0], dtype=float)
    if probabilities.ndim != 1 or probabilities.size != len(artifacts.class_names):
        raise RuntimeError("The model returned an unexpected probability vector.")
    if not np.all(np.isfinite(probabilities)):
        raise RuntimeError("The model returned non-finite prediction values.")

    ranked_indices = np.argsort(probabilities)[::-1]
    best_index = int(ranked_indices[0])
    best_raw_label = str(artifacts.label_encoder.inverse_transform([best_index])[0])
    top_predictions = []
    for index in ranked_indices[: min(3, len(ranked_indices))]:
        raw_label = str(artifacts.label_encoder.inverse_transform([int(index)])[0])
        top_predictions.append(
            {
                "language": display_language_name(raw_label),
                "confidence": float(probabilities[int(index)]),
            }
        )
    second = float(probabilities[int(ranked_indices[1])]) if len(ranked_indices) > 1 else 0.0
    best_probability = float(probabilities[best_index])
    nonzero_tokens = int(np.count_nonzero(padded))

    return {
        "language": display_language_name(best_raw_label),
        "raw_language": best_raw_label,
        "confidence": best_probability,
        "margin": best_probability - second,
        "top_predictions": top_predictions,
        "nonzero_tokens": nonzero_tokens,
        "sequence_length": artifacts.max_length,
    }


def detect_language(
    text: str,
    mode: str = "local",
    artifacts: ModelArtifacts | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> dict[str, Any]:
    """Detect locally; ``hybrid`` remains an alias for local mode."""
    is_valid, validation_error = validate_input_text(text)
    if not is_valid:
        return {"success": False, "error": validation_error}

    mode = (mode or "hybrid").strip().lower()
    if mode not in {"hybrid", "local", "rnn"}:
        return {"success": False, "error": "Unsupported detection mode."}

    if mode == "rnn":
        if artifacts is None:
            return {"success": False, "error": "The legacy RNN model is unavailable."}
        try:
            rnn_result = predict_with_rnn(text, artifacts)
        except Exception as exc:
            return {"success": False, "error": f"RNN prediction failed: {exc}"}
        return {
            "success": True,
            "final_language": rnn_result["language"],
            "method": "Legacy RNN (17 languages)",
            "local": None,
            "rnn": rnn_result,
            "warnings": [],
        }

    if mode not in {"hybrid", "local"}:
        return {"success": False, "error": "Unsupported detection mode."}

    try:
        local_result = detect_language_locally(text)
    except Exception:
        return {"success": False, "error": "The bundled multilingual language model is unavailable."}

    uncertainty_reasons = get_uncertainty_reasons(
        text,
        local_result,
        confidence_threshold,
        margin_threshold,
    )
    is_uncertain = bool(uncertainty_reasons)
    return {
        "success": True,
        "final_language": "Uncertain" if is_uncertain else local_result["language"],
        "method": "Multilingual local detector",
        "local": local_result,
        "rnn": None,
        "warnings": ["Not enough evidence for a reliable language prediction."] if is_uncertain else [],
    }
