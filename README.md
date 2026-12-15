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
| 2.2.2 F Decision rule | p ≤ T_low → Acceptable, p ≥ T_high → Defective, di antaranya → Needs review (default 0.30 / 0.70, bisa diubah di Settings) |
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
