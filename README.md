# 🧵 Pengenalan Motif Uis Nipes Karo dengan CNN MobileNetV2

Aplikasi desktop berbasis **Tkinter** untuk melakukan analisis preprocessing, ekstraksi fitur Convolutional Neural Network (CNN) menggunakan arsitektur **MobileNetV2**, dan klasifikasi motif kain adat Uis Nipes Karo secara interaktif.

---

## 📸 Fitur Antarmuka Baru (3-Kolom Workflow)

Aplikasi telah diredesain sepenuhnya dengan **Tema Soft & Bright** (terang dan lembut) yang terbagi menjadi tiga tahapan alur kerja transparan:

### 1. Preprocessing Gambar
*   **Gambar Original**: Menampilkan berkas gambar motif asli yang diunggah.
*   **Hasil Resize**: Menampilkan hasil ubah ukuran ke dimensi target input model ($224 \times 224$ piksel).
*   **Citra Grayscale**: Visualisasi hasil konversi gambar berwarna menjadi citra keabuan (grayscale).
*   **Normalisasi Piksel**: Visualisasi nilai piksel yang dinormalisasi ke rentang $[-1, 1]$ dalam bentuk matriks grid $5 \times 5$.

### 2. Ekstraksi Fitur CNN (MobileNetV2)
*   **Peta Aktivasi (Overlay Heatmap)**: Menampilkan area fokus model berdasarkan ekstraksi rata-rata filter konvolusi tingkat tinggi (*convolutional features* dari MobileNetV2 base).
*   **Filter Channel Representatif**: Grid visualisasi 2x2 yang memperlihatkan respons filter dari channel konvolusi ke-100, 300, 600, dan 900.
*   **Vektor Fitur GAP (1280-D)**: Representasi visual 2D (matriks $32 \times 40$ dengan colormap Viridis) dari *Global Average Pooling* yang menjadi representasi numerik akhir sebelum proses klasifikasi.

### 3. Klasifikasi & Probabilitas
*   **Deteksi Tepi (Pola Motif)**: Ekstraksi kontur fisik motif uis menggunakan operator Canny untuk analisis struktur visual.
*   **Hasil Klasifikasi**: Menampilkan gambar input dengan banner Rose Red berisi prediksi kelas motif dan persentase akurasi model.
*   **Grafik Probabilitas per Kelas**: Diagram batang horizontal interaktif yang membandingkan kecenderungan prediksi terhadap 6 kelas target.

---

## 📁 Struktur Direktori Proyek

```text
pengenalan_motif_uis/
│
├── dataset/
│   ├── train/            # Dataset latih (6 kelas motif)
│   ├── val/              # Dataset validasi
│   └── test/             # Dataset uji
│
├── models/
│   └── model_cnn.h5      # Berkas model terlatih Keras/TensorFlow
│
├── src/
│   ├── preprocessing.py  # Skrip preprocessing dataset
│   ├── build_model.py    # Pembuatan arsitektur MobileNetV2
│   ├── train.py          # Proses training model
│   └── evaluate.py       # Evaluasi performa model
│
├── main.py               # Aplikasi utama (Tkinter GUI)
├── requirements.txt      # Daftar dependensi pustaka python
└── README.md             # Dokumentasi proyek
```

---

## 🚀 Cara Memulai & Menjalankan Aplikasi

### 1. Persiapan Lingkungan (Environment Setup)
Pastikan Python telah terinstal di komputer Anda (disarankan versi 3.10 ke atas). Pasang seluruh pustaka dependensi yang dibutuhkan:
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi GUI
Eksekusi berkas `main.py` melalui command-line atau terminal:
```bash
python main.py
```

### 3. Langkah Penggunaan Aplikasi
1.  Klik tombol **📂 Pilih Gambar** pada kolom 1 untuk memuat gambar motif.
2.  Klik **⚙️ Preproses Gambar** untuk mengubah dimensi ke $224 \times 224$ piksel dan menormalisasi nilai pikselnya.
3.  Klik **🧠 Ekstrak Fitur CNN** pada kolom 2 untuk menjalankan ekstraksi fitur convolutional MobileNetV2 dan menampilkan representasi fiturnya secara real-time.
4.  Klik **🔍 Jalankan Klasifikasi** pada kolom 3 untuk memprediksi kelas motif Karo dan melihat persentase kepercayaan serta perbandingan probabilitas antar kelas.
