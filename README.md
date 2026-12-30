# Peramalan Permintaan Produk–Gudang H+7

**Seven-Day Product–Warehouse Demand Forecasting (CRISP-DM)**

Penulis: Galuh Sanjaya Putra dan Cahyo Prianto, Universitas Logistik dan Bisnis Internasional.

Repository ini berisi notebook CRISP-DM, konfigurasi model beku, skrip audit/reproduksi, tabel validasi, grafik berbahasa Inggris, serta prototipe API/frontend untuk peramalan permintaan tujuh hari ke depan.

> **Penting:** repository ini adalah paket penelitian dan reproduksi, bukan sistem inventori yang telah divalidasi secara independen. Prediksi tidak boleh dipakai sebagai keputusan stok otomatis tanpa validasi operasional tambahan.

## Isi repository

- `CRISP_DM_XGBoost_RandomForest_H7_FINAL_Audit_Reviewer.ipynb` — notebook utama dan workflow CRISP-DM.
- `run_locked_audit.py` — menjalankan refit konfigurasi terpilih yang dikunci serta pemeriksaan audit.
- `plot_english.py` — membuat grafik berbahasa Inggris dari hasil audit.
- `verify_scaled_errors.py` — memeriksa skala MASE/RMSSE, sensitivitas denominator, dan benchmark aktivitas rendah.
- `audit_methods.py` — fungsi pendukung audit.
- `forecast_pipeline_h7.py` — preprocessing dan inference untuk model H+7.
- `api_h7.py` — backend FastAPI untuk prediksi.
- `app_h7.py` — frontend Streamlit.
- `audit_results/` — tabel ringkasan hasil audit yang telah dieksekusi.
- `Referensi_EECCIS_H7_Zotero_Mendeley.ris` — referensi untuk Zotero/Mendeley.
- `requirements.txt` — dependency Python yang digunakan.

## Prasyarat

- Windows 10/11 dengan PowerShell, atau sistem operasi lain dengan terminal yang setara.
- Python **3.12**.
- Git atau ekstraktor ZIP.
- Koneksi internet untuk mengunduh dataset dan dependency.
- Jupyter/VS Code untuk membuka notebook.

Sebelum memulai, buka terminal di folder root repository, yaitu folder yang berisi `README.md`, notebook, dan `requirements.txt`.

## 1. Siapkan lingkungan Python

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika `py -3.12` tidak ditemukan, gunakan executable Python 3.12 yang telah terpasang:

```powershell
C:\Path\To\Python312\python.exe -m venv .venv
```

### Linux/macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependency utama yang dicatat dalam audit:

- NumPy 2.3.5
- pandas 2.2.3
- scikit-learn 1.8.0
- XGBoost CPU 3.5.0
- SHAP 0.54.1

Perbedaan versi runtime dapat mengubah hasil prediksi.

## 2. Siapkan dataset

1. Unduh dataset publik **Product Demand Forecasting** dari Kaggle:
   https://www.kaggle.com/datasets/felixzhao/productdemandforecasting
2. Simpan archive asli sebagai `Dataset.zip` di folder root repository.
3. Jangan mempublikasikan ulang data sebelum memeriksa lisensi dataset.

Archive yang dianalisis memiliki SHA-256:

```text
2bf973d5318637ae0cfbe78b363932e6c996ac47dcbbd8eab14798ae82cb6812
```

Periksa hash di Windows PowerShell:

```powershell
Get-FileHash .\Dataset.zip -Algorithm SHA256
```

Jika hash tidak sama, jangan melanjutkan reproduksi dengan archive tersebut. Unduh ulang dataset atau gunakan archive yang sesuai.

## 3. Pilih jalur penggunaan

### Jalur A — Jalankan notebook lengkap

Gunakan jalur ini untuk melihat seluruh workflow CRISP-DM, eksplorasi, pemodelan, evaluasi, dan tahap deployment.

1. Aktifkan environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Buka `CRISP_DM_XGBoost_RandomForest_H7_FINAL_Audit_Reviewer.ipynb` melalui VS Code atau Jupyter.
3. Pilih kernel Python dari `.venv`.
4. Jalankan semua cell dengan **Run All**.
5. Pastikan `Dataset.zip` berada di folder root.

Notebook menyimpan hasil ke beberapa lokasi:

- `audit_outputs/` — hasil audit/reproduksi yang dibuat oleh skrip atau notebook.
- `audit_results/` — tabel ringkasan yang telah dieksekusi dan disertakan.
- `outputs/model_h7.joblib` — model untuk prototipe deployment, jika tahap deployment notebook telah dijalankan sampai selesai.

Notebook memiliki bagian audit reviewer 5.19 yang melakukan refit ulang konfigurasi yang dikunci tanpa memilih ulang model setelah test. Metrik notebook asli dipertahankan dan dibedakan dari refit terpisah.

### Jalur B — Jalankan audit/refit terkunci lebih cepat

Gunakan jalur ini untuk menjalankan audit terpisah tanpa menjalankan seluruh notebook.

```powershell
python run_locked_audit.py --dataset .\Dataset.zip
python plot_english.py --dataset .\Dataset.zip
python verify_scaled_errors.py --dataset .\Dataset.zip
```

Urutan perintah di atas penting:

1. `run_locked_audit.py` membuat/refit model terpilih yang dikunci dan menulis hasil ke `audit_outputs/`.
2. `plot_english.py` membaca hasil audit tersebut dan membuat grafik berbahasa Inggris di `audit_outputs/`.
3. `verify_scaled_errors.py` melakukan pemeriksaan independen skala MASE/RMSSE dan menulis CSV pemeriksaan tambahan ke `audit_outputs/`.

Jika ingin memakai dataset dari lokasi lain:

```powershell
python run_locked_audit.py --dataset C:\Data\Dataset.zip
python plot_english.py --dataset C:\Data\Dataset.zip
python verify_scaled_errors.py --dataset C:\Data\Dataset.zip
```

`verify_scaled_errors.py` juga mendukung opsi:

```text
--predictions <file_csv>
--out <folder_output>
```

Contoh:

```powershell
python verify_scaled_errors.py --dataset .\Dataset.zip --predictions .\audit_outputs\predictions_retained.csv --out .\audit_outputs
```

Catatan: `run_locked_audit.py` bukan hanya refit satu model. Skrip tersebut juga menjalankan pemeriksaan duplicate sensitivity, leakage, bootstrap, scaled error, grouped metrics, dan tuning TSB.

### Jalur C — Jalankan prototipe API + Streamlit

Deployment hanya dapat dijalankan setelah `outputs/model_h7.joblib` berhasil dibuat oleh tahap modeling/deployment notebook.

1. Pastikan file berikut ada:

   ```text
   outputs/model_h7.joblib
   ```

2. Aktifkan environment dan jalankan API pada terminal pertama:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn api_h7:app --host 127.0.0.1 --port 8000
   ```

3. Buka terminal kedua, aktifkan environment, lalu jalankan frontend:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app_h7.py
   ```

4. Buka URL Streamlit yang ditampilkan terminal, biasanya:

   ```text
   http://localhost:8501
   ```

5. Unggah CSV/ZIP riwayat permintaan, pilih tanggal origin Minggu, centang bahwa riwayat lengkap sampai origin, lalu klik **Prediksi 7 hari**.

Frontend memanggil API pada `http://127.0.0.1:8000` secara default. Untuk memakai URL API lain:

```powershell
$env:FORECAST_API_URL="http://127.0.0.1:8000"
streamlit run app_h7.py
```

API juga dapat diuji langsung melalui:

```text
http://127.0.0.1:8000/docs
```

Endpoint utama:

- `GET /health` — memeriksa API dan ketersediaan model.
- `POST /predict` — menerima CSV/ZIP, tanggal origin, dan konfirmasi riwayat lengkap.
- `POST /recommend` — menghitung rekomendasi tambahan stok berdasarkan input pengguna.

## Format input untuk deployment

CSV atau ZIP harus memuat kolom berikut:

```text
Product_Code
Warehouse
Product_Category
Date
Order_Demand
```

`Date` harus dapat dibaca sebagai tanggal. `Order_Demand` dapat berupa angka atau format negatif dalam tanda kurung, misalnya `(10)` untuk -10. Nilai negatif tidak dianggap permintaan positif dan dipisahkan dalam audit.

Untuk API:

- ZIP harus berisi tepat satu file CSV.
- Ukuran upload maksimum adalah 30 MiB.
- Riwayat harus lengkap sampai tanggal origin.
- Origin sebaiknya merupakan hari Minggu, sesuai desain horizon H+7.

## Output utama

### Audit/refit

`run_locked_audit.py` menghasilkan, antara lain:

- `audit_outputs/predictions_retained.csv`
- `audit_outputs/reproduction_metrics.csv`
- `audit_outputs/bootstrap.csv`
- `audit_outputs/tsb_tuning.csv`
- `audit_outputs/scaled_errors.csv`
- `audit_outputs/grouped_metrics.csv`
- `audit_outputs/leakage.csv`
- `audit_outputs/duplicate_sensitivity.csv`
- `audit_outputs/locked_refit_models.joblib`

`verify_scaled_errors.py` menghasilkan:

- `audit_outputs/scaled_errors_independent.csv`
- `audit_outputs/mase_sensitivity.csv`
- `audit_outputs/low_activity_zero_benchmark.csv`

### Prototipe deployment

API mengembalikan:

- model yang dipakai,
- tanggal origin,
- jumlah pasangan eligible,
- audit input,
- metrik historis,
- prediksi per produk/gudang untuk tujuh hari.

Frontend menampilkan total kebutuhan, jumlah pasangan eligible, distribusi gudang, filter produk/gudang, unduhan CSV, serta kalkulator rekomendasi stok.

## Hasil penelitian yang perlu dibedakan

Repository membedakan tiga jenis hasil:

1. **Metrik notebook asli** — hasil dari notebook penelitian awal.
2. **Refit konfigurasi terkunci** — dijalankan ulang secara terpisah dengan konfigurasi yang telah dipilih, tanpa reseleksi setelah test.
3. **Pemeriksaan diagnostik tambahan** — validasi skala, sensitivitas denominator, leakage, duplicate, dan benchmark aktivitas rendah.

Ringkasan refit terkunci:

- XGBoost: WAPE 68.89%
- Random Forest: WAPE 72.32%
- TSB tuned: WAPE 70.27%
- XGBoost vs tuned TSB: interval bootstrap 95% untuk selisih WAPE adalah [-2.80, 0.21] poin persentase.

Interval tersebut tidak membuktikan bahwa XGBoost secara statistik unggul terhadap tuned TSB. WAPE dan bias notebook asli tetap dipertahankan dan tidak diganti oleh refit terpisah.

Pemeriksaan tambahan memeriksa MASE/RMSSE dengan skala mingguan training-only, sensitivitas denominator mendekati nol, serta WAPE aktivitas rendah. Pemeriksaan ini bersifat diagnostik dan tidak melakukan reseleksi model.

## Kutipan dan referensi

Import `Referensi_EECCIS_H7_Zotero_Mendeley.ris` ke Zotero atau Mendeley. Pilih gaya IEEE numbered pada Word, lalu verifikasi dan relink citation fields dengan plugin Word Zotero lokal sebelum submission.

Tidak ada Zotero library aktual yang terhubung atau disinkronkan saat package ini dibuat.

## Repository publik dan lisensi

Repository publik yang disebut dalam package:

https://github.com/galuhsanjayaputra1/Prediksi-Kebutuhan-Barang-H-7

Jika hendak mempublikasikan ulang isi package:

- jangan commit `Dataset.zip`,
- jangan commit `*.joblib`,
- jangan commit `.venv/`,
- jangan commit credential atau file privat,
- pertahankan revisi optimization lama dalam Git history,
- pilih lisensi secara eksplisit,
- catat commit/tag baru dalam manuskrip setelah notebook publik dapat diakses dan diverifikasi.

Package ini belum dipush oleh pembuat package, sehingga exact matching public revision belum dapat diverifikasi.

## Batasan

- Bukan sistem inventori produksi.
- Tidak menggantikan validasi operasional dan business rules.
- Prediksi bukan jumlah stok aktual.
- Pasangan produk/gudang baru atau tidak aktif mungkin tidak memenuhi syarat.
- Metrik historis tidak menjamin performa pada data masa depan.
- Runtime/version berbeda dapat mengubah prediksi.
- Model prototipe tidak menambahkan selector deployment yang tidak diminta dalam audit.
#   D e m a n d _ F o r e c a s t _ H 7  
 