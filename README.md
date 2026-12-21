# JCDSAH-027_Beta

Repository final project Job Connector Data Science, kelas JCDSAH-027.

- Group: Beta
- Dataset: Bank Marketing Campaign
- Members:
  - Elbert Joss Susantong
  - Aaron Juvan Martua Sihombing
  - Gustaf David S Sitorus

## Project Overview & Business Problem

Kampanye pemasaran langsung (*telemarketing*) produk deposito berjangka (*term deposit*) sering kali menghadapi tingkat konversi yang rendah (**11,25%**) apabila seluruh prospek dihubungi tanpa prioritas [0.1.3]. Panggilan yang tidak terarah menyebabkan pembengkakan biaya operasional *contact center* (agen kontrak, lembur, dan biaya telepon) sekaligus menurunkan produktivitas petugas [0.1.3].

**Tujuan Utama Proyek:**
1. **Machine Learning Lead Scoring:** Membangun model klasifikasi untuk memperkirakan probabilitas nasabah berlangganan deposito (`y = yes`), dengan mengutamakan metrik **Recall** agar calon deposan potensial tidak terlewat (*False Negative* rendah) tanpa mengorbankan kelayakan biaya (*Precision*) [0.1.2, 0.1.3].
2. **Simulasi Cost–Benefit Analysis (CBA):** Mengukur dampak finansial penerapan model selama 3 tahun dibandingkan metode pemilihan acak [0.1.2, 0.1.3].
3. **Interactive Streamlit App & Tableau Public Dashboard:** Menyediakan alat bantu operasional bagi tim *telemarketing* untuk mengurutkan daftar prioritas kontak (*lead scoring*) [0.1.2] serta *dashboard* analitik bagi *stakeholder* non-teknis.

---

## Machine Learning Pipeline & Evaluation

### 1. Data Preprocessing & Feature Engineering
- **Data Cleaning:** Menghapus **12 baris duplikat** (tersisa 41.176 observasi) dan menyaring *outlier* menggunakan metode **IQR** pada fitur `age` dan `campaign` hingga diperoleh **38.316 observasi bersih** [0.1.3].
- **Preventing Data Leakage:** Menghapus kolom `duration` karena durasi panggilan baru diketahui setelah panggilan selesai dilakukan [0.1.3].
- **Feature Engineering:**
  - Menambahkan fitur biner `previously_contacted` (`0` jika `pdays = 999`, `1` jika pernah dihubungi sebelumnya) [0.1.2, 0.1.3].
  - Menyederhanakan kategori `basic.4y`, `basic.6y`, dan `basic.9y` pada kolom `education` menjadi `middle.school` [0.1.2, 0.1.3].
  - Mengonversi `month` dan `day_of_week` ke dalam urutan numerik [0.1.2, 0.1.3].
- **Encoding, Scaling & Imbalance Handling:** Menggunakan `ColumnTransformer` (`StandardScaler` untuk fitur numerik, `BinaryEncoder` untuk fitur kategorikal kardinalitas tinggi `job` & `education`, dan `OneHotEncoder` untuk fitur kategorikal lainnya) dengan pembagian data *stratified* **80:20** (30.652 *train* / 7.664 *test*) serta penanganan *class imbalance* menggunakan `class_weight="balanced"`, **SMOTE**, dan **Random Under-Sampling (RUS)** [0.1.3].

### 2. Perbandingan Model & Hasil Evaluasi (Data Uji: 7.664 Observasi)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tuned Logistic Regression (`class_weight='balanced'`)** | **78,14%** | **28,93%** | **64,73%** | **39,99%** | **77,82%** |
| SMOTE Logistic Regression | 78,88% | 29,53% | 63,34% | 40,28% | 77,64% |
| RUS Logistic Regression | 77,65% | 28,46% | 65,20% | 39,62% | 77,84% |
| Random Forest | 89,08% | 52,87% | 26,68% | 35,47% | 75,78% |
| Gradient Boosting | 90,21% | 69,05% | 23,55% | 35,12% | 79,27% |
| Extra Trees | 87,94% | 44,32% | 28,07% | 34,38% | 74,24% |
| Decision Tree | 84,64% | 32,12% | 32,83% | 32,47% | 62,09% |

- **Model Terpilih (`model.joblib`):** **Tuned Logistic Regression (`C=100`, `class_weight='balanced'`)** [0.1.2, 0.1.3]. Dari 1.929 prospek uji yang diprediksi positif (~25% dari total daftar), model berhasil menjaring **558 dari 862 deposan aktual (Recall 64,7%)** dengan tingkat konversi daftar panggilan meningkat dari **11,2%** menjadi **28,9%** [0.1.2, 0.1.3].

---

## Simulasi Cost–Benefit Analysis (CBA 3 Tahun)

Berdasarkan skenario **2.000 kandidat per batch** dan **1.000 batch per tahun** [0.1.2, 0.1.3]:
- **Efisiensi Volume Panggilan:** Jumlah kontak turun 50% dari **1.000.000 panggilan/tahun** (acak) menjadi **500.000 panggilan/tahun** (prioritas model) [0.1.2, 0.1.3].
- **Peningkatan Akuisisi Deposan:** Perkiraan deposan meningkat dari **112.000/tahun** menjadi **145.000/tahun** [0.1.2, 0.1.3].
- **Dampak Finansial (Proyeksi 3 Tahun):** Biaya rutin turun dari Rp20 miliar menjadi Rp15 miliar/tahun, menghasilkan tambahan manfaat bersih sebesar **Rp37,75 miliar dalam 3 tahun** (sudah memperhitungkan biaya implementasi Tahun 1 sebesar Rp2 miliar dan *maintenance* Rp1 miliar/tahun) [0.1.2, 0.1.3].

---

## Aplikasi Streamlit (Lead Scoring & CBA Simulator)

Aplikasi web interaktif dibangun menggunakan **Streamlit** (`app.py`) dengan 3 fitur utama [0.1.2]:
1. **Evaluasi Model:** Menampilkan metrik *Recall*, *Precision*, dan *Confusion Matrix* pada 7.664 observasi uji [0.1.2].
2. **Demo Daftar Prioritas:** Memungkinkan pengguna mengunggah file CSV prospek (`contoh_prospek.csv`), menghitung skor probabilitas menggunakan `model.joblib`, mengurutkan prospek paling potensial, dan mengunduh hasil daftar prioritas (`prioritas_kontak.csv`) [0.1.2].
3. **Simulasi CBA Tiga Tahun:** Simulator interaktif untuk mengubah parameter bisnis (jumlah batch, biaya per kontak, kontribusi per deposan, dan biaya infrastruktur) serta memvisualisasikan proyeksi manfaat bersih kumulatif [0.1.2].

---

## 📊 Business Dashboard (Tableau Public)

🔗 **Link Dashboard Interaktif:** [Masukkan Link Tableau Public Kelompok Kalian Di Sini](https://tableau.com)

### 1. Business Goal Alignment
- **Stakeholder Utama:** *Head of Retail Banking*, *Marketing Campaign Manager*, dan *Telemarketing Operations Lead* [0.1.3].
- **Tujuan Bisnis Dashboard:** Membantu pengambil keputusan non-teknis mengoptimalkan strategi penargetan segmen nasabah, kanal komunikasi, dan batas frekuensi panggilan untuk meningkatkan *conversion rate* sekaligus menekan biaya *contact center* [0.1.3].
- **KPI / Metrik Utama & Alasan Pemilihan:**
  - **Success Rate / Conversion Rate (`% y = yes`):** Metrik prioritas utama untuk menilai efisiensi dan kualitas konversi tiap segmen [0.1.3].
  - **Total Nasabah Dihubungi (*Total Records*):** Mengukur skala jangkauan dan beban kerja agen [0.1.3].
  - **Total Deposan (*Successful Subscriptions*):** Mengukur volume absolut akuisisi deposito agar tim tidak terjebak pada segmen berkonversi tinggi namun berpopulasi sangat kecil.
  - **Rata-rata Frekuensi Panggilan (`AVG(campaign)`):** Mengukur efisiensi kontak untuk mencegah kejenuhan nasabah (*over-contacting*).

### 2. Visualisasi & Key Insights
- **KPI Summary Cards:** Ringkasan makro performa kampanye (*Total Records*, *Successful Subscriptions*, *Success Rate*, dan *Avg. Contacts*).
- **Tren Bulanan (*Combo Chart*):** Membandingkan volume panggilan (*bar*) dan *Success Rate* (*line*) per bulan (`month`), memperlihatkan bahwa bulan bervolume tinggi (seperti Mei) memiliki tingkat konversi lebih rendah dibanding bulan dengan penargetan lebih selektif [0.1.3].
- **Performa Profil Pekerjaan & Usia (*Sorted Bar Chart with Highlight*):** Mengurutkan segmen `job` dari konversi tertinggi ke terendah (*student* 32,39%, *retired* 18,99%, *unemployed* 14,94%) dengan *highlight* warna pada segmen unggulan dan *grey-out* pada segmen berkonversi rendah [0.1.3].
- **Dampak Frekuensi Panggilan (`campaign`):** Konversi turun dari **12,49%** (1 kontak) menjadi **8,28%** (4–6 kontak), mendasari rekomendasi pembatasan maksimal 3 kali panggilan per nasabah [0.1.3].
- **Riwayat Kampanye Sebelumnya (`poutcome` & `previously_contacted`):** Nasabah dengan riwayat sukses pada kampanye sebelumnya (`poutcome = success`) memiliki tingkat konversi sangat tinggi (**64,72%**) [0.1.3].

### 3. Visual Design & Usability
- **Alur Visual (*Overview → Detail*):** Tata letak *top-to-bottom* dari ringkasan KPI di bagian atas, tren dan segmen utama di tengah, hingga detail operasional panggilan di bagian bawah.
- **Interaktivitas:** Dilengkapi *Global Filter* (seperti filter Bulan) dan aksi *Use as Filter* antar-grafik sehingga *stakeholder* non-teknis dapat melakukan *drill-down* secara mandiri.

---
