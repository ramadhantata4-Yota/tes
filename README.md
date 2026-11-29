# Analisis Spatio-Temporal Gempa Bumi Menggunakan ST-DBSCAN

Repositori ini berisi kode dan eksperimen untuk analisis pengelompokan (*clustering*) data gempa bumi berbasis ruang dan waktu (*spatio-temporal*) menggunakan algoritma **ST-DBSCAN**.

## Struktur Repositori

```text
analisis-gempa-stdbscan/
├── data/
│   └── katalog_gempa_v2.csv   # Dataset katalog gempa bumi
├── eksperimen.ipynb           # Notebook utama untuk menjalankan eksperimen & visualisasi
├── preparation.py             # Modul pra-pemrosesan (preprocessing) data
├── stdb.py                    # Implementasi algoritma ST-DBSCAN
├── requirements.txt           # Daftar library Python yang dibutuhkan
└── README.md                  # Dokumentasi proyek
```

> **Catatan:** Folder `output/tabel` dan `output/gambar` akan dibuat secara otomatis ketika notebook dijalankan.

## Dataset

Penelitian ini menggunakan dataset `katalog_gempa_v2.csv` yang ditempatkan di dalam folder `data/`.
*(Opsional: Jika file dataset tidak ikut diunggah karena batas ukuran GitHub, silakan unduh dataset melalui [tautan sumber dataset/Kaggle/BMKG di sini] lalu simpan ke dalam folder `data/` dengan nama `katalog_gempa_v2.csv`.)*

## Instalasi

Pastikan Python (disarankan versi 3.9 atau lebih baru) sudah terpasang di perangkat Anda.

1. **Clone repositori ini:**
   ```bash
   git clone https://github.com/username-kamu/analisis-gempa-stdbscan.git
   cd analisis-gempa-stdbscan
   ```

2. **(Opsional) Buat dan aktifkan virtual environment:**
   ```bash
   python -m venv venv
   # Untuk Windows:
   venv\Scripts\activate
   # Untuk macOS/Linux:
   source venv/bin/activate
   ```

3. **Install seluruh library yang diperlukan:**
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan

1. Jalankan Jupyter Notebook atau buka folder proyek ini menggunakan VS Code:
   ```bash
   jupyter notebook
   ```
2. Buka file `eksperimen.ipynb`.
3. Pilih **Run All** untuk menjalankan seluruh tahapan mulai dari pra-pemrosesan data, pemodelan ST-DBSCAN, evaluasi, hingga pembuatan visualisasi.
4. Hasil tabel dan grafik akan tersimpan otomatis di dalam folder `output/`.

## Library Utama

* `numpy` & `pandas` — Pengolahan dan manipulasi data
* `scipy` & `scikit-learn` — Komputasi ilmiah dan metrik evaluasi
* `matplotlib` — Visualisasi hasil klasterisasi
* `jupyter` — Lingkungan eksekusi notebook

## Penulis

* Elsa Khairunisa, Afifa Azza Ayuningtias, Muh.Tata Ramadhan[https://github.com/ramadhantata4-Yota/KELOMPOK4_DATA_MINING /Khairunisaelsa97@gmail.com, fazzahafi@gmail.com, ramadhantata4@gmail.com]*
