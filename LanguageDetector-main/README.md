# Language Detection AI — Multilingual Language Detection

A Streamlit language-identification app using an offline multilingual detector. The supplied SimpleRNN is retained as a legacy comparison model and supports only its original 17 languages.

## What is included

- Offline fastText detector for 176 languages, with a focused Japanese/Chinese tie-breaker
- Your existing `simple_rnn_model.h5` (preserved as a legacy model; not retrained)
- Your existing `tokenizer.pkl` (contains the tokenizer and label encoder; reused)
- Your original `Language Detection.csv` dataset
- Streamlit UI with local multilingual detection, confidence thresholds, and uncertainty display
- No network/API dependency for language detection
- Setup scripts, environment template, tests, and architecture notes
- Original EDA notebook and an updated inference notebook

## Requirements

- 64-bit Python 3.11 is recommended.
- Install packages from `requirements.txt`.
- Language detection works offline and does not require an API key.

The supplied H5 file reports Keras version 3.12.0 and uses the TensorFlow backend. The tokenizer pickle references Keras 3 legacy Tokenizer and records scikit-learn 1.7.2. The requirements pin TensorFlow 2.20.0, Keras 3.12.0, and scikit-learn 1.7.2 to keep the saved artifact environment consistent.

## Setup on Windows (PowerShell)

Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use Command Prompt instead:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Deploy on Streamlit Community Cloud

Push the project root to a GitHub repository, including `requirements.txt` and all model files under `saved_model/`. Select `app.py` as the app entrypoint. No API secrets or external service configuration are required. The optional `.env` file only overrides local thresholds and is excluded from Git.

## Run the application

```bash
python -m streamlit run app.py
```

Or use `run_windows.bat` after creating the `.venv` and installing requirements.

Streamlit will print a local URL, normally `http://localhost:8501`.

## Detection modes

### Multilingual local

Uses the fastText 176-language model locally and supports languages beyond the 17 labels in the supplied RNN. Low-confidence, close, or short inputs are shown as **Uncertain** rather than sent to an external service.

### Legacy RNN (17 languages)

Runs the originally supplied SimpleRNN and tokenizer. This mode is retained for comparison and cannot identify languages outside its original 17 classes.

## Verify your installation

```bash
python scripts/verify_environment.py
```

This checks dependencies, runs a local multilingual sample, loads the legacy model and tokenizer, verifies the input sequence length and runs one RNN sample prediction. It does **not** train either model.

For a fair RNN evaluation, first fill `evaluation_template.csv` with independently labelled held-out examples, then run:

```bash
python scripts/evaluate_rnn.py --csv evaluation_template.csv
```

This reports accuracy and class-wise precision/recall without retraining. Do not evaluate only on the training CSV and call that a generalisation score. See `DATASET_NOTES.md` for the supplied dataset distribution.

Run helper tests:

```bash
python -m unittest discover -s tests -v
```

The tests cover input validation, label display normalization, legacy RNN behavior, confidence-based uncertainty, and multilingual regression samples.

## Important note about the existing model

Inspection of the provided saved H5 file found an input shape of `[None, 60]`, whereas the original `app.py` padded inputs to 80 tokens. This rebuild uses the model's own declared input length (60 for this artifact), rather than the old hard-coded value. The trained weights and pickle file are preserved as supplied; no retraining is required.

The legacy dataset contains 10,337 rows across 17 language labels. It does not include Japanese or Polish, so the legacy RNN cannot predict those languages. The source CSV includes the spellings `Portugeese` and `Sweedish`; the app displays these as Portuguese and Swedish without modifying the encoder or training data.

## Privacy and reliability

- All text processing stays local; user text is not sent to an external API.
- Do not submit passwords, private messages, or other sensitive information.
- Model confidence scores are not guaranteed to be calibrated probabilities.
- Very short or ambiguous text can be genuinely impossible to identify reliably. The app can return **Uncertain** rather than force a label.
- No language detector can guarantee perfect results. Evaluate on an independent, correctly labelled test set before making accuracy claims.

## Project structure

```text
LanguageDetection-AI/
├── app.py
├── config.py
├── detector.py
├── requirements.txt
├── .env.example
├── ARCHITECTURE.md
├── DATASET_NOTES.md
├── evaluation_template.csv
├── saved_model/
│   ├── simple_rnn_model.h5
│   ├── lid.176.ftz
│   ├── tokenizer.pkl
│   └── dataset/Language Detection.csv
├── utils/
│   ├── decision.py
│   ├── language_utils.py
│   ├── local_language.py
│   └── text_validation.py
├── scripts/verify_environment.py
├── scripts/evaluate_rnn.py
├── tests/test_local_detection.py
├── eda.ipynb
└── prediction.ipynb
```

## Third-party language model

The bundled `saved_model/lid.176.ftz` is the compressed 176-language fastText language-identification model. It is distributed under [Creative Commons Attribution-ShareAlike 3.0](https://creativecommons.org/licenses/by-sa/3.0/); see the [official fastText model documentation](https://fasttext.cc/docs/en/language-identification.html) for model details and citations.

---

**Author:** Rehan Akhtar  
**Project:** Language Detection using Deep Learning and Local Language Identification
