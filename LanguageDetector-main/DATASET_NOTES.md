# Notes on the supplied training dataset

The supplied `saved_model/dataset/Language Detection.csv` contains 10,337 rows across 17 language labels. The label counts below were calculated from the provided CSV; the CSV and model artifacts are included unchanged.

| Dataset label | Rows |
|---|---:|
| English | 1,385 |
| French | 1,014 |
| Spanish | 819 |
| Portugeese | 739 |
| Italian | 698 |
| Russian | 692 |
| Sweedish | 676 |
| Malayalam | 594 |
| Dutch | 546 |
| Arabic | 536 |
| Turkish | 474 |
| German | 470 |
| Tamil | 469 |
| Danish | 428 |
| Kannada | 369 |
| Greek | 365 |
| Hindi | 63 |

## Implications

The class distribution is imbalanced: Hindi has far fewer examples than English, French, or Spanish. This can contribute to weaker predictions for underrepresented languages. The offline multilingual detector broadens coverage but cannot guarantee a correct answer.

For a future model-improvement phase, create a separate balanced and representative training set, preserve a held-out test set, and compare class-wise precision/recall before and after retraining. That would be a separate optional change; this rebuilt application does not retrain the supplied model.

The source CSV also spells two labels `Portugeese` and `Sweedish`. The UI normalizes these labels to `Portuguese` and `Swedish` for display only. The stored label encoder is not rewritten.

The saved RNN cannot output Japanese, Polish, or any language outside these 17 classes. The application now uses fastText's 176-language model for default local predictions; the RNN remains available only as a legacy comparison mode. A focused Lingua tie-break handles close Japanese/Chinese predictions. Short, mixed, transliterated, or ambiguous text can still be uncertain and should be evaluated with representative held-out samples.

As a smoke test, the local detector scored 98.33% on the 10,337 rows in this supplied CSV; per-class accuracy ranged from 88.6% for Danish to 100% for Kannada, Malayalam, Tamil, and Greek. The local confidence/margin/short-text checks reported all 173 mismatches as uncertain in this run. This is not an independent generalization score because the corpus may overlap model-development data; use a separately collected held-out set before making accuracy claims.
