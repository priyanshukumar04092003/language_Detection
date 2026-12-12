# Architecture and inference flow

## Components

- `app.py`: Streamlit interface, mode selection, routing controls and result display.
- `detector.py`: coordinates multilingual local and explicitly selected legacy RNN prediction paths.
- `utils/local_language.py`: uses the fastText 176-language model offline, with a two-language Lingua tie-break for close Japanese/Chinese scores.
- `config.py`: project paths, environment variables, model selection and routing defaults.
- `utils/decision.py`: applies local confidence, top-two margin, and short-input uncertainty checks.
- `utils/language_utils.py`: display-only correction for misspelled labels in the original dataset.
- `utils/text_validation.py`: input validation and size limits.

## Modes

1. **Multilingual local**: uses fastText for local detection; low-confidence, close, or short inputs are reported as uncertain.
2. **Legacy RNN**: runs the original 17-class saved model for comparison.

## Model compatibility detail

The supplied H5 model has an input layer shaped `[None, 60]`. The original Streamlit inference code used `maxlen=80`, which does not match the saved model's declared input length. The rebuilt prediction function reads the model input length at runtime and pads/truncates to 60 for this model. The model, tokenizer, label encoder and source CSV are copied into this project unchanged.

## Important interpretation notes

- RNN softmax scores may be poorly calibrated; the app does not present them as guaranteed probabilities.
- Model confidence scores may be miscalibrated and are not guarantees.
- The LLM cannot guarantee detection of all transliterated or code-mixed text. Ambiguous input should be reported as uncertain.
- Text processing is entirely local. User text is not transmitted to an external service.
- No model training, fine-tuning, or automatic artifact modification occurs.
