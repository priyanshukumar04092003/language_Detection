"""Input validation shared by the Streamlit UI and prediction service."""
from config import MAX_INPUT_CHARACTERS


def validate_input_text(text: str) -> tuple[bool, str | None]:
    if not isinstance(text, str) or not text.strip():
        return False, "Please enter some text before running detection."
    if len(text) > MAX_INPUT_CHARACTERS:
        return False, f"Text is too long. Please keep it under {MAX_INPUT_CHARACTERS:,} characters."
    if "\x00" in text:
        return False, "The input contains an unsupported null character."
    return True, None
