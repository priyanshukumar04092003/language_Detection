"""Check required files/packages and load the saved model without training."""
from pathlib import Path
from importlib.metadata import version
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    print("Language Detection AI - environment verification")
    print("Project:", ROOT)
    required = [
        ROOT / "saved_model" / "simple_rnn_model.h5",
        ROOT / "saved_model" / "lid.176.ftz",
        ROOT / "saved_model" / "tokenizer.pkl",
        ROOT / "saved_model" / "dataset" / "Language Detection.csv",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        for path in missing:
            print("MISSING:", path)
        return 1
    print("Saved model, tokenizer and dataset files: found")

    try:
        import tensorflow as tf
        import keras
        import streamlit
        import fasttext
        import lingua
        import sklearn
        print("TensorFlow:", tf.__version__)
        print("Keras:", keras.__version__)
        print("Streamlit:", streamlit.__version__)
        print("fastText language model:", version("fasttext-wheel"))
        print("Lingua CJK tie-breaker:", version("lingua-language-detector"))
        print("scikit-learn:", sklearn.__version__)
    except Exception as exc:
        print("Dependency import failed:", repr(exc))
        print("Install dependencies with: python -m pip install -r requirements.txt")
        return 2

    try:
        from utils.local_language import detect_language_locally
        local_sample = detect_language_locally("This is a local multilingual detector check.")
        print("Local multilingual detector sample:", local_sample["language"])

        from detector import load_model_artifacts, predict_with_rnn
        artifacts = load_model_artifacts()
        print("Model input sequence length:", artifacts.max_length)
        print("Number of output classes:", len(artifacts.class_names))
        print("Classes:", ", ".join(artifacts.class_names))
        sample = predict_with_rnn("This is a language detection test.", artifacts)
        print("Sample prediction:", sample["language"])
        print("Sample top score:", f"{sample['confidence']:.4f}")
    except Exception as exc:
        print("Saved artifact load/prediction failed:", repr(exc))
        return 3

    print("Verification completed. No model training was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
