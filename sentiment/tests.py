from django.test import TestCase
from django.urls import reverse

from sentiment.predictor import get_evaluation_summary, predict_sentiment
from sentiment.preprocessing import LABEL_MAPPING, preprocess_text


class PreprocessingTests(TestCase):
    def test_preprocess_cleans_urls_mentions_numbers_and_punctuation(self):
        raw = "Halo @admin! Cek https://example.com #uji123 Pelayanan BAGUS, 100% mantap!!!"
        self.assertEqual(preprocess_text(raw), "halo cek pelayanan bagus mantap")

    def test_preprocess_handles_none_and_symbols_only(self):
        self.assertEqual(preprocess_text(None), "")
        self.assertEqual(preprocess_text("12345 !@# $%^"), "")


class PredictorTests(TestCase):
    def test_predict_sentiment_returns_valid_structure(self):
        result = predict_sentiment("Pelayanan petugas sangat ramah dan hasil memuaskan.")
        self.assertIn(result["label_id"], LABEL_MAPPING)
        self.assertEqual(result["label_name"], LABEL_MAPPING[result["label_id"]])
        self.assertEqual(len(result["probabilities"]), 3)
        total_pct = sum(item["probability_pct"] for item in result["probabilities"])
        self.assertAlmostEqual(total_pct, 100.0, delta=0.1)

    def test_predict_sentiment_rejects_empty_cleaned_text(self):
        with self.assertRaises(ValueError):
            predict_sentiment("12345 !!! ???")

    def test_evaluation_summary_contains_real_metrics(self):
        summary = get_evaluation_summary()
        self.assertEqual(summary["dataset"]["raw_rows"], 12609)
        self.assertGreater(summary["dataset"]["test_rows"], 0)
        self.assertEqual(len(summary["confusion_matrix"]["matrix"]), 3)
        self.assertGreater(summary["metrics"]["accuracy"], 0.0)


class SentimentViewTests(TestCase):
    def test_get_index_renders_only_uji_kalimat_workspace(self):
        response = self.client.get(reverse("sentiment:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Klasifikasi Sentimen Teks Bahasa Indonesia")
        self.assertContains(response, "Pengujian Kalimat")
        self.assertContains(response, "Hasil Prediksi")
        self.assertContains(response, "Belum ada teks yang dianalisis")
        self.assertNotContains(response, "<nav")
        self.assertNotContains(response, "Implementasi TF-IDF dan Logistic Regression")
        self.assertNotContains(response, "Ringkasan Evaluasi Model")
        self.assertNotContains(response, "Audit Dataset")

    def test_post_valid_comment_renders_prediction(self):
        response = self.client.post(
            reverse("sentiment:index"),
            {"komentar": "Saya sangat puas dan senang dengan pelayanan sekolah ini."},
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Kelas Sentimen Terprediksi")
        self.assertContains(response, "Distribusi Probabilitas Kelas")
        self.assertContains(response, "Hasil Preprocessing Teks")

    def test_post_empty_comment_shows_validation_error(self):
        response = self.client.post(reverse("sentiment:index"), {"komentar": "   "})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Input perlu diperbaiki")

    def test_post_symbols_only_shows_validation_error(self):
        response = self.client.post(reverse("sentiment:index"), {"komentar": "9999 !!!"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Input perlu diperbaiki")
