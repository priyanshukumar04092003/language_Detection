"""Confidence and input-length checks for local prediction uncertainty."""
from config import SHORT_TEXT_CHARACTER_THRESHOLD


def get_uncertainty_reasons(
    text: str,
    prediction_result: dict,
    confidence_threshold: float,
    margin_threshold: float,
) -> list[str]:
    reasons: list[str] = []
    confidence = float(prediction_result.get("confidence", 0.0))
    margin = float(prediction_result.get("margin", 0.0))
    if confidence < confidence_threshold:
        reasons.append(f"Local detector confidence is below {confidence_threshold:.0%}")
    if margin < margin_threshold:
        reasons.append(f"Top-two prediction margin is below {margin_threshold:.0%}")
    if len(text.strip()) <= SHORT_TEXT_CHARACTER_THRESHOLD:
        reasons.append("Input is short and may not contain enough language evidence")
    return reasons
