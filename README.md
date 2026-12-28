# 📚 Lentera Aksara — Book Genre Classifier

### Klasifikasi Otomatis Genre Buku Berdasarkan Sinopsis Menggunakan BiLSTM dan DistilBERT Berbasis Web dengan Explainable AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?logo=streamlit)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/thedevastator/comprehensive-literary-greats-dataset)
[![Models](https://img.shields.io/badge/Models-2-blue)](#-arsitektur-model)
[![XAI](https://img.shields.io/badge/XAI-LIME-orange)](#-explainable-ai-lime)

> **Status proyek:** Aplikasi web telah di-deploy ke Streamlit Community Cloud ([buka live demo](https://book-fitruy.streamlit.app/)) dan seluruh metrik berasal dari `model/results.json`.

---

## 📋 Daftar Isi

- [Ringkasan Proyek](#-ringkasan-proyek)
- [Dataset](#-dataset)
- [Arsitektur Model](#-arsitektur-model)
- [Hasil dan Analisis](#-hasil-dan-analisis)
- [Explainable AI (LIME)](#-explainable-ai-lime)
- [Fitur Web](#-fitur-web)
- [Instalasi](#-instalasi)
- [Cara Penggunaan](#-cara-penggunaan)
- [Live Demo](#-live-demo)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi](#-teknologi)
- [Keterbatasan dan Pengembangan](#-keterbatasan-dan-pengembangan)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)

---

## 🎯 Ringkasan Proyek

### Latar Belakang

Penerbit, perpustakaan, dan toko buku daring perlu memberi label genre pada ribuan judul. Pelabelan manual
lambat dan tidak konsisten antar petugas. Sinopsis buku sudah tersedia hampir pada setiap judul, sehingga
genre dapat diprediksi otomatis dari teks sinopsis.

### Tujuan

1. Membangun sistem klasifikasi genre buku dari teks sinopsis (**Text Data**).
2. Membandingkan dua model deep learning: **BiLSTM** (dilatih dari awal) dan **DistilBERT** (fine-tuning model pretrained).
3. Menjelaskan alasan prediksi model dengan **Explainable AI (LIME)**.
4. Mendeploy sistem sebagai aplikasi web yang dapat dicoba publik.

### Konteks Akademik

- **Mata kuliah**: Machine Learning, Kelas B
- **Institusi**: Universitas Muhammadiyah Malang, Laboratorium Informatika
- **Jenis tugas**: Ujian Akhir Praktikum (UAP) / Final Exam
- **Tema**: Culture

---

## 📊 Dataset

| Item | Keterangan |
| --- | --- |
| **Sumber** | [Kaggle: Comprehensive Literary Greats Dataset](https://www.kaggle.com/datasets/thedevastator/comprehensive-literary-greats-dataset) (The Devastator) |
| **File** | `books_1.Best_Books_Ever.csv` |
| **Ukuran file mentah** | 52.478 baris × 25 kolom (memenuhi syarat minimum 50.000 data teks, yang berlaku untuk data mentah) |
| **Baris dengan `description` dan `genres` terisi** | 51.140 (dengan daftar genre tidak kosong: 47.087) |
| **Jumlah data setelah preprocessing** | 39.824 (train 31.859 / validation 3.982 / test 3.983) |
| **Kolom input** | `description` (sinopsis) |
| **Kolom target** | `genres` → `label` (hasil pemetaan ke 12 kelas) |
| **Jumlah kelas** | 12 |
| **Bahasa teks** | Inggris (disaring dengan heuristik rasio stopword ≥ 0,20, bukan dari kolom `language`) |

### Pembentukan Label

Kolom `genres` pada file mentah berisi **beberapa genre sekaligus** dalam satu sel. Strategi yang dipakai:

- **Jenis masalah**: single-label multi-class (12 kelas, satu keluaran softmax).
- **Aturan pembentukan label**: genre halus dipetakan ke 12 kelas lewat `CLASS_MAP` (misalnya Urban Fantasy, Paranormal, dan Vampires → *Fantasy & Paranormal*; Mystery, Thriller, Crime, dan Suspense → *Mystery, Thriller & Crime*; Manga, Comics, dan Graphic Novels → *Comics & Graphic*). Label sebuah buku adalah kelas dari **genre pertama dalam daftar yang ada di `CLASS_MAP`**. Tag non-genre seperti Fiction, Adult, Novels, Audiobook, Literature, dan Contemporary tidak dijadikan label. Buku yang tidak punya genre di `CLASS_MAP` dibuang.
- **Alasan**: single-label menghasilkan satu confusion matrix dan satu metrik utama (macro-F1) sehingga perbandingan BiLSTM vs DistilBERT bersih, dan penjelasan LIME terarah ke satu kelas prediksi. Penggabungan genre halus yang berdekatan mengikuti pengelompokan kategori pada dataset Goodreads UCSD dan menjaga setiap kelas punya data yang cukup (kelas terkecil 667 data).
- **Asumsi yang belum diverifikasi**: urutan genre dalam daftar mencerminkan prioritas (contoh baris yang diperiksa konsisten dengan asumsi ini, tetapi tidak dibuktikan).

### Distribusi Kelas

| Kelas | Train | Val | Test | Total | Persentase |
| --- | --- | --- | --- | --- | --- |
| Fantasy & Paranormal | 6.217 | 777 | 777 | 7.771 | 19,51% |
| Nonfiction | 5.756 | 719 | 720 | 7.195 | 18,07% |
| Romance | 4.515 | 564 | 565 | 5.644 | 14,17% |
| Young Adult | 3.009 | 376 | 377 | 3.762 | 9,45% |
| Mystery, Thriller & Crime | 2.889 | 361 | 362 | 3.612 | 9,07% |
| Historical Fiction | 2.740 | 342 | 343 | 3.425 | 8,60% |
| Classics | 1.798 | 225 | 224 | 2.247 | 5,64% |
| Science Fiction | 1.416 | 177 | 177 | 1.770 | 4,44% |
| Comics & Graphic | 1.178 | 147 | 147 | 1.472 | 3,70% |
| Children | 1.011 | 127 | 126 | 1.264 | 3,17% |
| Horror | 796 | 100 | 99 | 995 | 2,50% |
| Poetry | 534 | 67 | 66 | 667 | 1,67% |

Rasio kelas terbesar : terkecil = 11,7 : 1. *Majority baseline* accuracy (selalu menebak kelas terbanyak) = 19,5%, sehingga macro-F1 dipakai sebagai metrik utama.

### Alur Preprocessing

| Tahap | Baris tersisa |
| --- | --- |
| Data mentah | 52.478 |
| `description` dan `genres` terisi | 51.140 |
| Daftar genre tidak kosong | 47.087 |
| Sinopsis ≥ 10 kata (setelah pembersihan) | 46.689 |
| Lolos filter bahasa Inggris (heuristik stopword ≥ 0,20) | 41.830 |
| Punya genre di `CLASS_MAP` | 39.952 |
| Buang grup sinopsis identik berlabel ambigu | 39.890 |
| Buang duplikat identik berlabel sama | **39.824** |

1. Muat CSV, ambil `description` dan `genres`, buang baris kosong dan daftar genre kosong (`[]`).
2. Pembersihan teks (huruf besar/kecil tidak diubah): decode entity dan hapus tag HTML (6 sinopsis), hapus URL (314), hapus boilerplate "Alternate cover edition of ISBN ..." (74), normalisasi tanda baca tipografis (17.677), pisahkan kalimat yang menempel (21.029), rapikan spasi (7.311).
3. Buang sinopsis kurang dari 10 kata, lalu terapkan filter bahasa Inggris.
4. Bentuk label dengan `CLASS_MAP` (lihat *Pembentukan Label*).
5. Buang duplikat: sinopsis identik dengan label berbeda dibuang seluruh salinannya, sinopsis identik dengan label sama disisakan satu.
6. Split stratified 80/10/10 dengan `random_state` = 42, dilakukan **sebelum** tokenizer atau vocabulary dibuat. Tidak ada sinopsis identik di dua split (diverifikasi dengan `assert`).
7. Tokenisasi: BiLSTM memakai tokenisasi kata sederhana (huruf kecil, regex) dengan vocab dari data train (vocab size 30.002 termasuk token `<pad>` dan `<unk>`, panjang maksimum 250 kata, sekitar persentil ke-90 panjang sinopsis); DistilBERT memakai tokenizer-nya sendiri (panjang maksimum 256 token).
8. Class imbalance: **class weight** dihitung hanya dari data train dengan rumus `n_train / (jumlah_kelas × n_train_kelas)` (Poetry 4,97 hingga Fantasy & Paranormal 0,43), disimpan di `class_weights.json`.

Augmentasi data: **tidak dipakai**.

---

## 🏗️ Arsitektur Model

### 1️⃣ BiLSTM (dilatih dari awal, PyTorch)

```
Input teks → huruf kecil + tokenisasi kata (maks. 250 kata)
    ↓
Embedding(vocab = 30.002, dim = 128, padding_idx = 0)
    ↓
Dropout(0,4)
    ↓
Bidirectional LSTM(hidden = 128, 1 layer)  →  keluaran 256 per posisi
    ↓
Max-pooling bermasker (padding diabaikan)
    ↓
Dropout(0,4) → Linear(256 → 12)  [logit; softmax saat prediksi]
```

| Konfigurasi | Nilai |
| --- | --- |
| Vocab | maks. 30.000 kata, frekuensi ≥ 2, dibangun dari data train saja |
| Optimizer / learning rate | Adam, 1e-3, clip gradien 1,0, ReduceLROnPlateau (faktor 0,5, sabar 1) |
| Loss function | Cross-entropy berbobot (class weight dari data train) |
| Batch size / epochs | 64 / maksimum 20 dengan early stopping (sabar 4) pada macro-F1 validation |
| Jumlah parameter | 4.107.532 |
| Epoch terbaik | 15 (berhenti lebih awal di epoch 19 oleh early stopping, sabar 4) |

### 2️⃣ DistilBERT (fine-tuning, Hugging Face Transformers + PyTorch)

| Konfigurasi | Nilai |
| --- | --- |
| Checkpoint pretrained | `distilbert-base-uncased` |
| Classification head | `DistilBertForSequenceClassification` (pre_classifier + classifier 12 kelas) |
| Optimizer / learning rate | AdamW, 2e-5, weight decay 0,01 (bias dan LayerNorm tanpa decay) |
| Jadwal learning rate | warmup 10% lalu turun linear |
| Loss function | Cross-entropy berbobot (class weight dari data train) |
| Batch size / epochs | 32 / 3, checkpoint dengan macro-F1 validation terbaik |
| Max sequence length | 256 token (sekitar 25% sinopsis terpotong) |
| Presisi | fp32 (run lokal GTX 1650 tanpa AMP; mendukung fp16 di GPU Colab) |
| Jumlah parameter | 66.962.700 |
| Epoch terbaik | 3 (epoch terakhir) |

### Peningkatan Akurasi

Arsitektur aplikasi (`src/models.py` dan `app.py`) sudah mendukung konfigurasi sistem akhir (`final_system.json`: ensemble berbobot DistilBERT + BiLSTM dan penyesuaian bias kelas). Namun pada run lokal saat ini (**GTX 1650, fp32**), **Bagian 7 notebook (eksperimen peningkatan akurasi) belum dijalankan**, sehingga aplikasi memakai **DistilBERT baseline** sebagai sistem akhir.

---

## 📈 Hasil dan Analisis

Seluruh angka di bawah ini diambil langsung dari [`model/results.json`](model/results.json) (hasil run lokal pada GPU GTX 1650 tanpa AMP/fp32).

### Perbandingan Model (data uji)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | Waktu latih |
| --- | --- | --- | --- | --- | --- |
| BiLSTM | 0,6259 | 0,5788 | 0,6428 | 0,5945 | 20,5 menit (1.231,6 dtk) |
| DistilBERT | 0,7622 | 0,7197 | 0,7602 | 0,7350 | 128,2 menit (7.692,0 dtk) |

Jumlah data uji 3.983 sinopsis; *majority baseline* accuracy 0,1951 (19,5%). Weighted-F1: BiLSTM **0,6357** dan DistilBERT **0,7665**.

**Apakah selisihnya nyata?** Bootstrap 1.000 kali pada data uji memberi interval kepercayaan 95% untuk macro-F1: BiLSTM **0,575** sampai **0,611**, DistilBERT **0,718** sampai **0,750**. Selisih (DistilBERT dikurangi BiLSTM) adalah **+0,1406** dengan interval 95% **+0,1206** sampai **+0,1601**, yang tidak mencakup 0.

### Kurva Training

| BiLSTM | DistilBERT |
| --- | --- |
| ![BiLSTM Loss dan Accuracy](assets/bilstm_curve.png) | ![DistilBERT Loss dan Accuracy](assets/distilbert_curve.png) |

**Interpretasi**:
- **BiLSTM**: loss latih terus turun tajam dari ~2,38 ke ~0,70, sementara loss validasi mulai mendatar setelah epoch 7 (sekitar 1,22–1,30) dan macro-F1 validasi melandai di sekitar 0,58 — tanda *overfitting* ringan hingga sedang. Epoch terbaik adalah **15**, dan early stopping (sabar 4) menghentikan pelatihan di epoch 19.
- **DistilBERT**: loss latih turun dari ~1,35 ke ~0,50 dalam 3 epoch. Loss validasi paling rendah di epoch 2 (~0,76) lalu naik tipis di epoch 3 (~0,78), tetapi **macro-F1 validasi (~0,703 → ~0,708 → ~0,730) dan akurasi validasi (~0,736 → ~0,742 → ~0,757) terus meningkat** hingga epoch 3, sehingga checkpoint epoch 3 dipilih sebagai model terbaik.

### Confusion Matrix

| BiLSTM | DistilBERT |
| --- | --- |
| ![BiLSTM Confusion Matrix](assets/bilstm_cm.png) | ![DistilBERT Confusion Matrix](assets/distilbert_cm.png) |

### Performa per Genre

![Perbandingan F1 per kelas](assets/f1_per_class.png)

| Genre | Data uji | BiLSTM F1 | DistilBERT F1 |
| --- | --- | --- | --- |
| Fantasy & Paranormal | 777 | 0,649 | 0,791 |
| Nonfiction | 720 | 0,815 | 0,921 |
| Romance | 565 | 0,703 | 0,780 |
| Young Adult | 377 | 0,514 | 0,618 |
| Mystery, Thriller & Crime | 362 | 0,605 | 0,743 |
| Historical Fiction | 343 | 0,504 | 0,694 |
| Classics | 224 | 0,453 | 0,671 |
| Science Fiction | 177 | 0,617 | 0,756 |
| Comics & Graphic | 147 | 0,608 | 0,796 |
| Children | 126 | 0,539 | 0,667 |
| Horror | 99 | 0,487 | 0,532 |
| Poetry | 66 | 0,640 | 0,851 |

DistilBERT unggul di seluruh 12 kelas. Kelas terkuat adalah **Nonfiction** (0,921); kelas terlemah adalah **Horror** (0,532) dan **Young Adult** (0,618). F1 kelas kecil (Poetry dengan 66 data uji, Horror dengan 99) lebih mudah berfluktuasi karena sedikit perubahan prediksi langsung menggeser angkanya.

### Analisis Kesalahan

- **Pasangan yang paling sering tertukar (DistilBERT)**: Fantasy & Paranormal diprediksi Young Adult (68 sinopsis; 8,8% dari kelasnya), Romance diprediksi Young Adult (53; 9,4%), Historical Fiction diprediksi Classics (40; 11,7%), Romance diprediksi Mystery, Thriller & Crime (32; 5,7%), Fantasy & Paranormal diprediksi Horror (28; 3,6%), dan Young Adult diprediksi Fantasy & Paranormal (28; 7,4%).
- **Pasangan yang paling sering tertukar (BiLSTM)**: Fantasy & Paranormal diprediksi Young Adult (118; 15,2%), Nonfiction diprediksi Classics (78; 10,8%), Historical Fiction diprediksi Classics (77; 22,4%), dan Fantasy & Paranormal diprediksi Romance (53; 6,8%).
- **Kemungkinan penyebab**: pasangan yang tertukar banyak melibatkan Young Adult (kategori audiens) dan Classics (status buku), bukan genre isi cerita yang murni, sehingga satu buku wajar tergolong beberapa kategori sementara label hanya genre pertama dalam daftar.
- **Recall lebih tinggi daripada precision**: recall rata-rata 0,760 vs precision 0,720 (DistilBERT) dan 0,643 vs 0,579 (BiLSTM). Pola ini sesuai dengan efek *class weight* yang mendorong model lebih sering memprediksi kelas minoritas.
- **Model terbaik**: **DistilBERT**, dengan macro-F1 **0,7350** dibanding **0,5945**, interval kepercayaan bootstrap 95% yang tidak tumpang tindih (+0,1206 s.d. +0,1601), dan lebih tinggi di seluruh kelas. Harganya: 66,96 juta parameter (~16× BiLSTM) dan waktu latih jauh lebih lama di GPU lokal tanpa fp16.

---

## 🔍 Explainable AI (LIME)

LIME menjelaskan satu prediksi dengan cara mengganggu teks input (menghapus sebagian kata), memantau
perubahan probabilitas keluaran model, lalu menyesuaikan model linear sederhana di sekitar teks tersebut.
Bobot linear itu menunjukkan kata mana yang mendorong atau menahan genre tertentu.

- Diterapkan pada: kedua model (BiLSTM dan DistilBERT) serta sistem akhir
- Pengaturan interaktif di web: 100–1.000 perturbasi (default 300 di halaman Prediksi, 200 di halaman Jelajahi Model), 5–15 kata ditampilkan (default 10)
- Penjelasan interaktif lengkap dapat dicoba langsung pada halaman **Prediksi** (Langkah 3) maupun **Jelajahi Model**; contoh visual di notebook tersimpan di [`source_code/UAP_ML_Klasifikasi_Genre_Buku.ipynb`](source_code/UAP_ML_Klasifikasi_Genre_Buku.ipynb).

Berikut contoh penjelasan LIME dari run notebook (bobot positif mendorong kelas prediksi, negatif menahannya):

| Contoh (kelas benar) | Model | Probabilitas kelas prediksi | Kata berbobot terbesar |
| --- | --- | --- | --- |
| #682 (Horror) | BiLSTM | 0,694 | horror (+0,50), drawings (−0,27), David (+0,20), illustrated (−0,13), funny (−0,10) |
| #682 (Horror) | DistilBERT | 0,906 | horror (+0,57), evil (+0,10), subversive (+0,09), Grotesque (+0,08), cult (+0,07) |
| #3090 (Romance) | BiLSTM | 0,688 | woman (+0,11), her (+0,10), Hannah (+0,09), romance (+0,08), man (+0,08), 2015 (+0,07) |
| #3090 (Romance) | DistilBERT | 0,972 | romance (+0,12), man (+0,06), woman (+0,05), her (+0,05), billionaire (+0,05), hot (+0,04) |
| #2382 (Science Fiction) | BiLSTM | 0,926 | earth (+0,40), Moon (+0,12), fell (+0,12), world (+0,08), years (+0,08) |
| #2382 (Science Fiction) | DistilBERT | tidak dicatat | Selene, nightmare, Moon, the, firewall, world (tanpa tanda bobot) |

**Interpretasi contoh**: pada contoh Horror dan Romance, kata yang namanya sama dengan genre ("horror", "romance") adalah pendorong terbesar di kedua model, sehingga sinopsis yang menyebut nama genre secara eksplisit relatif mudah. Pada contoh #682, "drawings" dan "illustrated" bernilai negatif karena mengarah ke kelas lain, dan itu masuk akal. BiLSTM juga memberi bobot positif besar pada nama dan angka yang tidak terkait genre ("David" +0,20 pada #682, "Hannah" +0,09 dan "2015" +0,07 pada #3090), sedangkan kata berbobot positif di DistilBERT umumnya kata isi (evil, cult, billionaire, hot). Ini hanya tiga contoh, sehingga merupakan ilustrasi, bukan bukti statistik.

Catatan: LIME bersifat lokal (satu sinopsis) dan memakai sampling acak, sehingga hasilnya dapat berbeda
antar eksekusi kecuali seed dikunci (di sini dikunci, `random_state` = 42).

---

## 🎨 Fitur Web

- [x] Input sinopsis (teks bebas, pilihan contoh, dan unggah berkas `.txt`)
- [x] Pilihan model: Sistem akhir, DistilBERT, atau BiLSTM
- [x] Prediksi genre beserta probabilitas tiap kelas (grafik batang interaktif)
- [x] Penjelasan LIME (sorotan kata pada teks + grafik bobot pendorong/penahan)
- [x] Perbandingan prediksi semua model untuk teks yang sama
- [x] Prediksi **batch CSV** (deteksi kolom teks otomatis, pratinjau, ringkasan distribusi, tanda peringatan kualitas teks, dan unduh hasil CSV hingga 500 baris)
- [x] Halaman **Jelajahi Model** (LIME interaktif, perbandingan F1 per kelas, pasangan kesalahan terbanyak) & **Performa & Tentang** (metrik uji, bootstrap CI95, confusion matrix, kurva training, metodologi & keterbatasan)
- [x] Antarmuka responsif (desktop, tablet, mobile) dengan tema kustom (`src/dashboard.css`)
- [x] Otomatisasi *keepalive* Streamlit Cloud via GitHub Actions (`.github/workflows/keepalive.yml`) dan skrip lokal (`scripts/keepalive.py`)

---

## 🚀 Instalasi

### Prasyarat

- Python 3.10 atau lebih baru
- pip atau [PDM](https://pdm-project.org/)
- RAM 8 GB+ disarankan untuk menjalankan DistilBERT
- GPU opsional (disarankan saat training; Google Colab dapat dipakai)

### 1. Clone Repository

```bash
git clone https://github.com/Trafit/uap-ml-synopsis-book-genre-classifier.git
cd uap-ml-synopsis-book-genre-classifier
```

### 2. Pasang Dependencies

**Dengan pip:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Dengan PDM:**

```bash
pip install pdm
pdm install
```

### 3. Siapkan Data (hanya jika ingin melatih ulang)

Data mentah tidak ikut di-commit. Unduh `books_1.Best_Books_Ever.csv` dari [Kaggle: Comprehensive Literary Greats Dataset](https://www.kaggle.com/datasets/thedevastator/comprehensive-literary-greats-dataset), lalu letakkan di folder `data/` (atau unggah saat bagian 0 notebook memintanya).

### 4. Siapkan Bobot Model

Bobot BiLSTM (sekitar 15,7 MB) ada di `model/bilstm/`. Bobot DistilBERT (~255 MB, `model.safetensors`) tidak ikut di-commit dan akan disimpan di Hugging Face Hub di bawah akun **Fitruy** (misalnya `Fitruy/book-genre-distilbert`; unggah isi folder `model/distilbert/` lewat CLI `huggingface-cli upload`).

---

## 💻 Cara Penggunaan

### Menjalankan Aplikasi Web

```bash
# bobot DistilBERT dari Hugging Face Hub
HF_MODEL_REPO=Fitruy/book-genre-distilbert streamlit run app.py
# Windows PowerShell: $env:HF_MODEL_REPO="Fitruy/book-genre-distilbert"; streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Jika bobot DistilBERT sudah ada di `model/distilbert/` (atau `model/distilbert_final/` bila memakai `final_system.json`), cukup jalankan `streamlit run app.py`.

### Menjalankan Pengujian

```bash
pip install -r requirements-dev.txt
pytest -q
```

Pengujian memakai model mini acak (tidak butuh model asli maupun internet) dan mencakup pembersihan teks, prediksi, serta alur aplikasi (prediksi, mode perbandingan, LIME).

### Melatih Ulang Model

Seluruh alur ada dalam satu notebook: [`source_code/UAP_ML_Klasifikasi_Genre_Buku.ipynb`](source_code/UAP_ML_Klasifikasi_Genre_Buku.ipynb) (Google Colab). Jalankan sel dari atas ke bawah. Notebook terbagi atas bagian:

| Bagian | Isi |
| --- | --- |
| 0 | Setup dan upload dataset (CSV diunggah manual) |
| 1 | Eksplorasi dataset dan penetapan kelas |
| 2 | Preprocessing, split stratified, dan class weight |
| 3 | Model BiLSTM |
| 4 | Model DistilBERT |
| 5 | Evaluasi dan perbandingan model |
| 6 | Explainable AI (LIME), diagnostik, dan ekspor model untuk web |
| 7 | Peningkatan akurasi (tuning, ensemble, bias kelas) dan ekspor sistem akhir |

Notebook dijalankan di Google Colab dengan GPU (T4). Seluruh hasil disimpan di disk lokal Colab, bukan Google Drive.

Seed yang dipakai: 42.

---

## 🌐 Live Demo

**[Buka aplikasi Lentera Aksara](https://book-fitruy.streamlit.app/)**

Hosting: **Streamlit Community Cloud** dengan bobot DistilBERT diunduh dari **Hugging Face Hub** (`Fitruy/book-genre-distilbert` via secret `HF_MODEL_REPO`) dan *keepalive* otomatis lewat `.github/workflows/keepalive.yml`.

---

## 📁 Struktur Proyek

```
uap-ml-synopsis-book-genre-classifier/
│
├── app.py                  # Aplikasi web Streamlit (4 halaman: Beranda, Prediksi, Jelajahi Model, Performa & Tentang)
├── requirements.txt        # Dependencies aplikasi (PyTorch CPU)
├── requirements-dev.txt    # + pytest
├── README.md               # Dokumen ini
├── .gitignore
├── .github/
│   └── workflows/
│       └── keepalive.yml   # Workflow GitHub Actions untuk keepalive Streamlit Cloud
├── .streamlit/
│   └── config.toml         # Konfigurasi dan tema Streamlit
│
├── source_code/
│   └── UAP_ML_Klasifikasi_Genre_Buku.ipynb      # Notebook utama (eksplorasi hingga evaluasi & ekspor)
│
├── model/
│   ├── label_map.json      # Pemetaan 12 kelas genre
│   ├── results.json        # Metrik evaluasi data uji untuk dashboard
│   ├── bilstm/             # bilstm.pt, vocab.json, config.json (baseline)
│   ├── distilbert/         # config.json & tokenizer (bobot model.safetensors di Hugging Face Hub)
│   ├── bilstm_final/       # Placeholder opsional jika Bagian 7 dijalankan
│   └── distilbert_final/   # Placeholder opsional jika Bagian 7 dijalankan
│
├── scripts/
│   └── keepalive.py        # Skrip keepalive lokal (cadangan opsional)
│
├── src/
│   ├── preprocessing.py    # Pembersihan teks (identik dengan notebook)
│   ├── models.py           # BiLSTM, DistilBERT, dan GenrePredictor
│   ├── explain.py          # LIME dan penyorotan kata
│   └── dashboard.css       # Gaya kustom dashboard Lentera Aksara
│
├── assets/                 # Gambar hasil (kurva training, confusion matrix, F1 per kelas)
└── tests/                  # Pengujian otomatis (pytest, memakai model mini acak)
```

---

## 🛠️ Teknologi

| Kategori | Teknologi |
| --- | --- |
| Bahasa | Python 3.10+ |
| Deep Learning | PyTorch (BiLSTM dan DistilBERT), Hugging Face Transformers |
| XAI | LIME |
| Data dan metrik | pandas, NumPy, scikit-learn |
| Visualisasi | Matplotlib |
| Web | Streamlit |
| Lingkungan | Google Colab (training), PDM / pip (lokal) |

---

## ⚠️ Keterbatasan dan Pengembangan

### Keterbatasan

- Satu buku dapat memiliki lebih dari satu genre, sedangkan sistem ini hanya memprediksi satu genre (genre pertama dalam daftar yang masuk `CLASS_MAP`). Genre sekunder sebuah buku tidak ikut diprediksi, dan 1.878 buku yang tidak punya genre di `CLASS_MAP` dibuang dari dataset.
- Filter bahasa memakai heuristik stopword, bukan detektor bahasa, sehingga sebagian sinopsis berbahasa Inggris dapat tersaring dan sebagian non-Inggris dapat lolos.
- **Kebocoran informasi antar split**: 58,0% buku di data uji punya pengarang yang juga ada di data latih, dan 31 sinopsis uji (0,78%) memiliki 100 karakter awal yang sama dengan sinopsis latih (near-duplicate). Skor uji dapat sedikit optimistis dibanding buku dari pengarang yang benar-benar baru.
- Sekitar 5,8% sinopsis latih masih memiliki kata menempel tanpa tanda baca (misalnya "JeffersonThe") akibat penghapusan tag di sumber data.
- Sekitar 1,1% sinopsis (444 dari 39.824) masih memuat frasa katalog edisi seperti "alternate cover ... ISBN" yang tidak tercakup aturan pembersihan. Frasa ini lebih sering muncul pada kelas Romance (27,9% dibanding 14,2% di seluruh data), sehingga berpotensi menjadi petunjuk semu. Perannya dalam prediksi diperiksa lewat LIME.
- Genre bersifat subjektif dan tumpang tindih (misalnya Fantasy dan Young Adult), sehingga sebagian kesalahan prediksi wajar.
- LIME hanya menjelaskan satu prediksi dan hasilnya dapat bervariasi antar eksekusi.

### Pengembangan

- Menjalankan Bagian 7 notebook di GPU dengan fp16 (misalnya Colab T4) untuk menguji ensemble DistilBERT + BiLSTM dan penyesuaian bias kelas (`final_system.json`).
- Beralih ke klasifikasi **multi-label** penuh agar genre sekunder buku ikut terprediksi (terutama untuk kategori tumpang tindih seperti Young Adult dan Classics).
- Menambahkan *group split* berdasarkan pengarang agar evaluasi bebas kebocoran pengarang antar train/val/test.
- Memperluas dukungan bahasa (misalnya sinopsis Bahasa Indonesia) menggunakan model multibahasa seperti XLM-RoBERTa atau mDeBERTa.
- Memperketat aturan pembersihan frasa katalog edisi (`alternate cover ... ISBN`) dan kata yang menempel.

---

## 📚 Referensi

### Dataset

- The Devastator. *Comprehensive Literary Greats Dataset*. Kaggle. https://www.kaggle.com/datasets/thedevastator/comprehensive-literary-greats-dataset

### Model dan Metode

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8).
- Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11).
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv:1910.01108*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD 2016*.

### Tools

- Streamlit Documentation: https://docs.streamlit.io/
- Hugging Face Transformers: https://huggingface.co/docs/transformers

---

## 👥 Kontributor

- **Tengku Rabbani Fitrah Jayakaton** (NIM: 202310370311427), pengembang

### Kontak

- GitHub: [@Trafit](https://github.com/Trafit)
- Email: [trafit121@gmail.com](mailto:trafit121@gmail.com)

---

**Dibuat untuk Ujian Akhir Praktikum Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang** | **Terakhir diperbarui**: 29 Desember 2026
