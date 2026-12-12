"""Central configuration for the Language Detection AI application."""
from pathlib import Path
import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


MODEL_PATH = BASE_DIR / "saved_model" / "simple_rnn_model.h5"
TOKENIZER_PATH = BASE_DIR / "saved_model" / "tokenizer.pkl"
DATASET_PATH = BASE_DIR / "saved_model" / "dataset" / "Language Detection.csv"
FASTTEXT_MODEL_PATH = BASE_DIR / "saved_model" / "lid.176.ftz"

# The saved H5 model's InputLayer is [None, 60]. detector.py reads this shape
# directly at runtime and uses this value only if the model has a dynamic input.
DEFAULT_MAX_SEQUENCE_LENGTH = 60
MAX_INPUT_CHARACTERS = int(os.getenv("MAX_INPUT_CHARACTERS", "10000"))

DEFAULT_CONFIDENCE_THRESHOLD = float(
    os.getenv("LOCAL_CONFIDENCE_THRESHOLD", os.getenv("RNN_CONFIDENCE_THRESHOLD", "0.85"))
)
DEFAULT_MARGIN_THRESHOLD = float(
    os.getenv("LOCAL_MARGIN_THRESHOLD", os.getenv("RNN_MARGIN_THRESHOLD", "0.15"))
)
SHORT_TEXT_CHARACTER_THRESHOLD = int(os.getenv("SHORT_TEXT_CHARACTER_THRESHOLD", "20"))

# Display-only corrections for label spelling in the original training dataset.
LANGUAGE_DISPLAY_NAMES = {
    "portugeese": "Portuguese",
    "portuguese": "Portuguese",
    "sweedish": "Swedish",
    "swedish": "Swedish",
    "bangla": "Bengali",
}
