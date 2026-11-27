# Klasifikasi Sentimen Teks Bahasa Indonesia

## Masalah yang diselesaikan
Membuat aplikasi web sederhana dengan Django untuk menebak sentimen kalimat atau komentar berbahasa Indonesia menjadi 3 kelas: Netral (0), Positif (1), dan Negatif (2)

## Dataset
Sumber: https://zenodo.org/records/15573525 (Dataset Corpus Indonesia)   Lisensi: CC-BY-4.0   Jumlah data: 12.609 baris

## Metode
1. Pembersihan teks: mengubah ke huruf kecil semua, hapus link, mention atau tagar, angka, tanda baca, dan merapikan spasi
2. Menghapus data yang kembar sebelum data dibagi supaya tidak ada kalimat yang sama persis muncul di data latih dan data uji
3. Mengubah teks menjadi angka dengan TF-IDF
4. Melatih model Logistic Regression memakai `class_weight='balanced'` karena jumlah data Netral (0) jauh lebih banyak dari Positif (1) dan Negatif (2), lalu simpan model dan TF-IDF ke file `.joblib` supaya web tidak perlu melatih ulang setiap kali dibuka

## Hasil & evaluasi
Pembagian data 80% latih dan 20% uji
- Accuracy: 76,31%
- Macro Precision: 73,85% | Macro Recall: 74,66% | Macro F1-Score: 74,21%
- Confusion Matrix [Netral, Positif, Negatif]: [[903, 93, 121], [83, 353, 69], [80, 79, 435]]

## Cara menjalankan
Pastikan Python 3.12 ke atas sudah terpasang (disarankan mengaktifkan virtual environment `.venv` terlebih dahulu) lalu jalankan:
```bash
pip install -r requirements.txt
python manage.py runserver
```
Lalu buka `http://127.0.0.1:8000/` di browser

## Refleksi singkat
Aplikasi web sudah bisa berjalan dengan lancar, proses prediksi cepat karena memakai file `.joblib` yang sudah tersimpan, dan pemisahan data latih uji sudah benar. Kekurangannya di dalam dataset sumber masih ada beberapa kalimat yang labelnya kurang sesuai dengan maknanya, selain itu model masih melihat kata satu per satu sehingga kalimat yang memakai kata "tidak" (misalnya "tidak bagus") atau kata gaul kadang masih salah tebak. Rencana untuk ke depan data yang labelnya masih keliru bisa dirapikan lagi dan ditambah kamus kata tidak baku supaya hasil tebakannya lebih tepat