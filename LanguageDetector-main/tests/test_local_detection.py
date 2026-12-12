import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detector import detect_language
from utils.decision import get_uncertainty_reasons
from utils.language_utils import display_language_name
from utils.text_validation import validate_input_text


class LanguageDetectionTests(unittest.TestCase):
    def test_display_name_fixes_original_dataset_typos(self):
        self.assertEqual(display_language_name("Portugeese"), "Portuguese")
        self.assertEqual(display_language_name("Sweedish"), "Swedish")

    def test_empty_input_rejected(self):
        valid, message = validate_input_text("   ")
        self.assertFalse(valid)
        self.assertTrue(message)

    def test_valid_input_accepted(self):
        self.assertEqual(validate_input_text("Bonjour"), (True, None))

    def test_null_character_rejected(self):
        valid, message = validate_input_text("hello\x00world")
        self.assertFalse(valid)
        self.assertTrue(message)

    def test_low_confidence_prediction_is_uncertain(self):
        reasons = get_uncertainty_reasons(
            "This is a longer example sentence.",
            {"confidence": 0.60, "margin": 0.30},
            0.85,
            0.15,
        )
        self.assertTrue(any("confidence" in reason.lower() for reason in reasons))

    def test_short_text_at_cutoff_is_uncertain(self):
        reasons = get_uncertainty_reasons(
            "12345678901234567890",
            {"confidence": 0.99, "margin": 0.80},
            0.85,
            0.15,
        )
        self.assertTrue(any("short" in reason.lower() for reason in reasons))

    @patch("detector.predict_with_rnn", return_value={"language": "French", "confidence": 0.91})
    def test_legacy_rnn_mode_remains_available(self, predict):
        result = detect_language("Bonjour tout le monde.", mode="rnn", artifacts=object())
        self.assertTrue(result["success"])
        self.assertEqual(result["final_language"], "French")
        self.assertEqual(result["method"], "Legacy RNN (17 languages)")
        predict.assert_called_once()

    def test_unsupported_mode_rejected(self):
        result = detect_language("Hello", mode="unsupported")
        self.assertFalse(result["success"])
        self.assertIn("Unsupported", result["error"])


class MultilingualRegressionTests(unittest.TestCase):
    def test_local_detector_identifies_supported_languages(self):
        from utils.local_language import detect_language_locally

        samples = {
            "Japanese": "今日はとても良い天気です。公園を散歩してから本を読みました。",
            "Polish": "Dzisiaj jest piękna pogoda. Po pracy pójdę na spacer i przeczytam książkę.",
            "Danish": "I dag er vejret meget godt. Efter arbejde går jeg en tur og læser en bog.",
            "English": "The weather is beautiful today. After work I will take a walk and read a book.",
            "Italian": "Oggi il tempo è molto bello. Dopo il lavoro farò una passeggiata e leggerò un libro.",
            "Swedish": "I dag är vädret mycket fint. Efter jobbet ska jag promenera och läsa en bok.",
            "Tamil": "இன்று வானிலை மிகவும் நன்றாக உள்ளது. வேலைக்குப் பிறகு நடந்து சென்று ஒரு புத்தகம் படிப்பேன்.",
            "Spanish": "Hoy hace muy buen tiempo. Después del trabajo voy a dar un paseo y leer un libro.",
            "French": "Il fait très beau aujourd’hui. Après le travail, je vais me promener et lire un livre.",
            "German": "Heute ist das Wetter sehr schön. Nach der Arbeit gehe ich spazieren und lese ein Buch.",
            "Arabic": "الطقس جميل جدا اليوم. بعد العمل سأذهب في نزهة وأقرأ كتابا.",
            "Bengali": "আজ আবহাওয়া খুব সুন্দর। কাজের পরে আমি হাঁটতে যাব এবং একটি বই পড়ব।",
            "Hindi": "आज मौसम बहुत अच्छा है। काम के बाद मैं टहलने जाऊँगा और किताब पढ़ूँगा।",
            "Urdu": "آج موسم بہت اچھا ہے۔ کام کے بعد میں سیر کے لیے جاؤں گا اور کتاب پڑھوں گا۔",
            "Assamese": "আজি বতৰটো বৰ ধুনীয়া। কামৰ পিছত মই খোজ কাঢ়িবলৈ যাম আৰু এখন কিতাপ পঢ়িম।",
            "Gujarati": "આજે હવામાન ખૂબ સરસ છે. કામ પછી હું ફરવા જઈશ અને પુસ્તક વાંચીશ.",
            "Kannada": "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ. ಕೆಲಸದ ನಂತರ ನಾನು ನಡಿಗೆಗೆ ಹೋಗಿ ಪುಸ್ತಕ ಓದುತ್ತೇನೆ.",
            "Malayalam": "ഇന്ന് കാലാവസ്ഥ വളരെ മനോഹരമാണ്. ജോലി കഴിഞ്ഞ് ഞാൻ നടക്കാൻ പോയി ഒരു പുസ്തകം വായിക്കും.",
            "Marathi": "आज हवामान खूप छान आहे. कामानंतर मी फिरायला जाईन आणि पुस्तक वाचेन.",
            "Russian": "Сегодня очень хорошая погода. После работы я пойду гулять и почитаю книгу.",
            "Dutch": "Het is vandaag mooi weer. Na het werk ga ik wandelen en een boek lezen.",
            "Greek": "Σήμερα έχει πολύ καλό καιρό. Μετά τη δουλειά θα πάω μια βόλτα και θα διαβάσω ένα βιβλίο.",
            "Korean": "오늘은 날씨가 정말 좋습니다. 퇴근 후 산책하고 책을 읽을 거예요.",
            "Chinese": "今天天气很好。下班后我会去散步，然后读一本书。",
            "Czech": "Dnes je krásné počasí. Po práci půjdu na procházku a přečtu si knihu.",
            "Turkish": "Bugün hava çok güzel. İşten sonra yürüyüşe çıkıp bir kitap okuyacağım.",
            "Portuguese": "Hoje está um dia muito bonito. Depois do trabalho vou passear e ler um livro.",
        }

        for expected, text in samples.items():
            with self.subTest(language=expected):
                result = detect_language_locally(text)
                self.assertTrue(result["success"])
                self.assertEqual(result["language"], expected)
                self.assertGreater(result["confidence"], 0.75)

    def test_indian_language_names_are_normalized(self):
        from utils.local_language import detect_language_locally

        samples = {
            "Odia": "ଆଜି ପାଗ ବହୁତ ସୁନ୍ଦର। କାମ ପରେ ମୁଁ ବୁଲିବାକୁ ଯିବି ଏବଂ ଏକ ବହି ପଢ଼ିବି।",
            "Punjabi": "ਅੱਜ ਮੌਸਮ ਬਹੁਤ ਸੋਹਣਾ ਹੈ। ਕੰਮ ਤੋਂ ਬਾਅਦ ਮੈਂ ਸੈਰ ਕਰਨ ਜਾਵਾਂਗਾ ਅਤੇ ਕਿਤਾਬ ਪੜ੍ਹਾਂਗਾ।",
        }
        for expected, text in samples.items():
            with self.subTest(language=expected):
                result = detect_language_locally(text)
                self.assertEqual(result["language"], expected)
                self.assertGreater(result["confidence"], 0.75)

    def test_low_confidence_nepali_and_sanskrit_are_uncertain(self):
        samples = {
            "Nepali": "हामी भोलि बिहान बजार जानेछौँ र ताजा तरकारी किन्नेछौँ।",
            "Sanskrit": "अद्य वातावरणं अतीव सुन्दरम् अस्ति। कार्यानन्तरं अहं भ्रमणाय गमिष्यामि पुस्तकं च पठिष्यामि।",
        }
        for expected, text in samples.items():
            with self.subTest(language=expected):
                result = detect_language(text, mode="local")
                self.assertEqual(result["local"]["language"], expected)
                self.assertEqual(result["final_language"], "Uncertain")

    def test_hybrid_mode_is_local_only_compatibility_alias(self):
        text = "Dzisiaj jest piękna pogoda. Po pracy pójdę na spacer i przeczytam książkę."
        local_result = detect_language(text, mode="local")
        hybrid_alias_result = detect_language(text, mode="hybrid")
        self.assertEqual(hybrid_alias_result, local_result)

    @patch("detector.detect_language_locally", side_effect=FileNotFoundError("missing model"))
    def test_local_mode_handles_missing_model(self, _local):
        result = detect_language("Hello, how are you today?", mode="local")
        self.assertFalse(result["success"])
        self.assertIn("multilingual language model is unavailable", result["error"])

    def test_ambiguous_short_text_is_uncertain(self):
        result = detect_language("hi", mode="local")
        self.assertTrue(result["success"])
        self.assertEqual(result["final_language"], "Uncertain")


if __name__ == "__main__":
    unittest.main()