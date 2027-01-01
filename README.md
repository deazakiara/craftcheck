# CraftCheck

Aplikasi web AI quality inspection untuk produk handmade (prototype: **handmade candles**).
Project ALP Artificial Intelligence — Team 10, Universitas Ciputra.

Foto lilin → model memprediksi **Acceptable / Potentially Defective / Needs Manual Review**,
lengkap dengan confidence score dan heatmap area yang memengaruhi prediksi.
User bisa mengoreksi prediksi, dan koreksi itu masuk ke dataset untuk training berikutnya.

## Fitur (sesuai proposal)

| Proposal | Di aplikasi |
|---|---|
| 2.2.1 Pre-processing | Validasi file gambar, resize 224×224, normalisasi ImageNet, split 70/15/15 **per product ID** (anti data leakage) |
| 2.2.2 B Transfer learning | Backbone **MobileNetV2 pretrained ImageNet** (ONNX) + classification head (1 neuron sigmoid, binary cross-entropy, class weight balanced). C dipilih dari validation set |
| 2.2.2 C Baseline | `training/train_keras.py --model baseline` (simple CNN from scratch) |
| 2.2.2 E Active learning | Feedback "It's acceptable / It's defective" + **Review queue** (uncertainty sampling: p paling dekat 0.5 di atas) |
| 2.2.2 F Decision rule | Skor sampai batas persetujuan efektif → Acceptable, mulai T_high → Defective, di antaranya → Needs review. Pengaturan awal 0,10 / 0,70. |
| 2.2.2 G Prediction output | Class, confidence, inference time, **heatmap (CAM)** |
| 2.3 Evaluation | Accuracy, precision, recall, F1, confusion matrix, inference time per split |

## Struktur folder

```
app/
  main.py          API FastAPI (upload, train, inspect, feedback, settings)
  vision.py        preprocessing, MobileNetV2 (ONNX Runtime), heatmap
  classifier.py    training head, metrics, decision rule
  storage.py       SQLite (foto, inspeksi, model, settings)
  static/          frontend (HTML + CSS + JavaScript biasa)
models/
  mobilenetv2_features.onnx   dibuat oleh scripts/prepare_backbone.py (MobileNetV2 ImageNet, output 1280×7×7)
training/
  train_keras.py   eksperimen offline (baseline CNN vs MobileNetV2 fine-tuning) untuk laporan
scripts/
  make_demo_data.py    bikin gambar lilin SINTETIS (khusus testing, bukan dataset asli)
  prepare_backbone.py  download + potong MobileNetV2 ONNX
  server_deploy.sh     dijalankan di server saat deploy
tests/             pytest end-to-end
```

## Jalankan di laptop

Butuh Python 3.10 atau lebih baru.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt onnx
python scripts/prepare_backbone.py   # download MobileNetV2 (sekali saja)
uvicorn app.main:app --reload
```

Buka http://127.0.0.1:8000, lalu:

1. **Dataset**: upload foto lilin bagus (Acceptable) dan cacat (Defective). Foto dari lilin fisik yang sama diberi **Product ID** yang sama.
2. **Train**: klik *Train new model* (minimal 3 foto per kelas di split train).
3. **Inspect**: ambil foto atau upload, lalu lihat hasil dan heatmap-nya.

Mau coba tanpa foto asli dulu? `python scripts/make_demo_data.py demo_data` membuat 80 gambar lilin sintetis.

Test: `pytest -q`

## Environment variables

| Nama | Default | Keterangan |
|---|---|---|
| `CRAFTCHECK_DATA_DIR` | `./data` | Lokasi foto, database SQLite, model hasil training |
| `CRAFTCHECK_ADMIN_KEY` | *(kosong)* | Kalau diisi, upload/train/feedback/settings butuh key ini (diisi di tab Settings) |
| `CRAFTCHECK_PORT` | `18765` | Port app di server (dipakai `server_deploy.sh`) |

## Pemeriksaan foto dan pelatihan

Setelah memperbarui aplikasi, **latih model sekali lagi** untuk mengaktifkan
augmentasi dan pemeriksaan kemiripan produk. Model lama tetap bisa dibuka.
Pemeriksaan kualitas foto langsung aktif. Aplikasi menambahkan kolom baru
ke database yang sudah ada dan mempertahankan riwayatnya.

1. Beri **Product ID yang sama** pada semua foto satu produk fisik, termasuk
   saat inspeksi dan pemberian umpan balik. Gunakan ID berbeda untuk produk
   lain. Jika ID kosong, aplikasi mengenali foto yang sama dari JPEG yang
   disimpan. Sudut pengambilan berbeda tetap memerlukan ID dari pengguna.
2. Unggah foto berlabel. Satu unggahan harus lolos seluruhnya. Foto berulang
   dengan label dan ID yang sama dilewati. Perbedaan label atau ID pada foto
   yang sama perlu diperiksa. Satu inspeksi hanya menerima satu umpan balik.
3. Foto dalam kelompok pelatihan mendapat tujuh variasi pada masukan 224 × 224
   (kecerahan 70% dan 130%, Gaussian blur σ=1, rotasi 90°, 180°, 270°
   dan cermin horizontal).
   Aplikasi menyimpan fitur tambahan sekali. Pelatihan ulang pertama pada data
   lama memakai JPEG tersimpan untuk membuat variasi. Jumlah minimum foto,
   metrik, validasi dan pengujian tetap dihitung dari foto asli.
4. Foto terlalu kecil, terlalu lebar atau tinggi, gelap, silau, kontras rendah
   atau sangat buram perlu diambil ulang. Aplikasi juga mencari bagian tepi
   foto yang tertutup bidang rata dengan batas yang jelas. Penghalang di
   tengah, bertekstur atau menyatu dengan latar masih dapat terlewat.
   Foto yang terlalu berbeda dari
   contoh pelatihan mendapat hasil `unsupported`. Kedua hasil ini tidak
   menghasilkan skor cacat, heatmap, atau entri antrean peninjauan.

Pemeriksaan kemiripan membandingkan fitur MobileNetV2 dengan pusat fitur tiap
variasi menggunakan kesamaan kosinus. Batas tiap variasi berasal dari persentil
pertama kemiripan foto latih dengan pusat tanpa foto itu sendiri, dikurangi
margin 0,06. Foto yang cocok dengan salah satu variasi bisa dilanjutkan.
Latar, sudut dan jenis produk baru dapat memengaruhi hasil. Uji terpisah pada
produk fisik yang belum pernah dilihat tetap diperlukan. Metrik klasifikasi
memakai semua foto uji dengan ambang 50%. Keputusan otomatis menggunakan
ambang efektif di Settings, dan `test_unsupported` mencatat jumlah foto uji di luar
rentang kemiripan.

### Batas persetujuan otomatis

Setelah memilih model, aplikasi memeriksa skor foto validasi asli. Jika
masing-masing kelas memiliki sedikitnya lima foto, aplikasi memilih batas
tertinggi dari 10%, 5%, 2%, atau 1% yang meloloskan paling banyak 5% dari
foto cacat pada validasi. Jika tidak ada yang memenuhi target, aplikasi
memakai 1% dan menampilkan peringatan di tab Train. Target ini tidak
menjamin hasil serupa pada foto baru. Foto uji tidak menentukan batas.

Model lama dan model dengan data validasi kurang memakai batas 5%.
Latih ulang untuk menyimpan batas khusus model. Settings memakai nilai yang
lebih rendah antara pengaturan pengguna dan batas model. Ambang penandaan
cacat tetap 70% secara default. Skor di antara kedua ambang masuk antrean
Review. Perubahan ini memengaruhi keputusan, sedangkan skor model tetap sama.

## Deploy (CI/CD)

Server: CloudPanel, site `ai.cloudcomp.my.id`, site user `cloudcomp-ai`.
Vhost nginx site ini sudah diubah supaya meneruskan semua request ke `127.0.0.1:18765` (uvicorn).

Workflow `.github/workflows/ci-cd.yml`:

1. Setiap push / pull request → **test** (pytest).
2. Push ke `main` dan test lulus → **deploy**: copy kode ke `/home/cloudcomp-ai/htdocs/ai.cloudcomp.my.id` lewat SSH, tulis `~/.craftcheck.env` (di luar web root) dari secrets, lalu `scripts/server_deploy.sh` meng-install dependency di virtualenv dan restart uvicorn. Script deploy mengecek `/healthz` di server sebelum dianggap berhasil.

Secrets yang diisi di GitHub → *Settings → Secrets and variables → Actions*:

| Secret | Isi |
|---|---|
| `SSH_PASSWORD` | password site user `cloudcomp-ai` (CloudPanel → site → Settings → Site User Settings) |
| `CRAFTCHECK_ADMIN_KEY` | key bebas untuk upload/train/feedback/settings di app |
| `SSH_PORT` *(opsional)* | kalau SSH server bukan port 22 |
| `SSH_PRIVATE_KEY` *(opsional)* | pengganti password, kalau pakai SSH key |

Data (foto, database, model) disimpan di `/home/cloudcomp-ai/craftcheck-data`, di luar folder kode, jadi nggak hilang saat deploy ulang.

## Catatan

- Heatmap memakai Class Activation Mapping. Untuk arsitektur GAP + 1 neuron seperti ini hasilnya setara dengan Grad-CAM. Heatmap menunjukkan perhatian model, bukan batas cacat yang pasti.
- Classification head di app = tahap *frozen backbone*. Fine-tuning layer atas MobileNetV2 dan perbandingan dengan baseline dijalankan dengan `training/train_keras.py`, misalnya di Google Colab.
- Backbone: MobileNetV2 dari [ONNX Model Zoo](https://github.com/onnx/models) (Apache-2.0), dari paper Sandler et al. (2018).
- Prediksi hanya membantu inspeksi manusia, bukan pengganti keputusan akhir quality control.
