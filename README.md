# ClassSense: YOLO hasil training + VLM lokal

Repositori proyek: https://github.com/ayunur14/pocyolovlm.git

Repositori sumber: https://github.com/ayunur14/active-learning-AI.git

Konfigurasi lokal berada di `local-config.json`. Default proyek ini:

- YOLO: `model/bestbaseline.pt`.
- Inferensi YOLO: ukuran input 1280, confidence awal 0,25; bobot tidak diganti.
- Video: `../../bulilas3/video/MVI_0004.MP4`.
- VLM: `HuggingFaceTB/SmolVLM-256M-Instruct`, di GPU yang sama dengan YOLO, melalui proses terpisah.
- Aplikasi: http://127.0.0.1:3000; YOLO: port 8000; VLM: port 8001.

## Menjalankan

Jalankan `start-local.cmd`, tunggu tulisan `Ready`, lalu buka http://127.0.0.1:3000. Jika video uji tersedia, video tersebut terpilih otomatis; jika tidak, pilih **Load Video** untuk mengunggah video. Klik **Start Real-Time Loop** untuk memutar video sekaligus menjalankan deteksi. Tombol **Detect Frame** memeriksa satu frame, sedangkan **Run VLM** menganalisis frame terakhir yang telah diperiksa YOLO.

Launcher memakai environment `.venv` jika tersedia, atau `test` sebagai alternatif. Nama kelas pada bounding box dibaca dari bobot YOLO yang dimuat, tanpa menggantinya dengan daftar kelas ONNX di Model Adapter.

Default VLM adalah **Realtime · latest YOLO frame (~1s)**: satu permintaan baru paling cepat setiap 1 detik, atau setelah inferensi sebelumnya selesai jika lebih lama. Frame terbaru tetap dianalisis ketika label/jumlah deteksi tidak berubah, termasuk 0 deteksi. Setiap hasil menampilkan nomor frame dan waktu video yang dianalisis. Proses VLM tidak ditunggu oleh loop YOLO. Frame lama dilewati mengikuti waktu pemutaran video, sehingga sistem tidak menumpuk antrean video. FPS inferensi berbeda dari FPS video sumber (50 FPS). Satu permintaan per model diproses dalam satu waktu; VLM hanya menyimpan satu frame terbaru bila masih sibuk.

Setelah perubahan backend, jalankan `start-local.cmd -Restart` untuk memuat ulang ketiga layanan, lalu tekan **Ctrl+F5** di browser. Jika video sudah mencapai 0:23, klik **Start Real-Time Loop** untuk memutar dari awal.

Jalankan dari CMD di folder proyek untuk menghentikan layanan yang dimulai launcher ini:

```cmd
stop-local.cmd
```

Log proses ada di `.runtime/*.log`. Status seluruh model: http://127.0.0.1:3000/api/local/health. Layanan hanya mendengarkan localhost.

## Setup ulang

Environment `.venv` menggunakan `--system-site-packages` agar PyTorch CUDA dan Ultralytics dari Python training yang sudah ada dapat dipakai tanpa mengganti environment training. Pada komputer ini Python dasarnya Python 3.10, PyTorch 2.7.1+cu118, dan GPU RTX 4060 Laptop 8 GB.

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe backend\download_models.py
npm.cmd ci
npm.cmd run build
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start-local.ps1
```

Untuk komputer lain, pastikan Python yang dipakai memiliki PyTorch CUDA dan torchvision yang kompatibel. Jika tidak ada GPU, ubah `device` menjadi `cpu` di `local-config.json`; performanya perlu diukur ulang. Bobot VLM disimpan di `.model-cache`, dan backend memuat cache secara offline saat startup. Tidak diperlukan API key untuk konfigurasi lokal ini. Detail model: [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).

## Pengujian

```powershell
npm.cmd run lint
npm.cmd run build
.\.venv\Scripts\python.exe backend\test_video.py
node backend\test_browser.mjs
```

Uji video berjalan mengikuti durasi sumber, mengirim frame ke API Express, mengukur FPS dan latensi, serta memverifikasi YOLO tetap berjalan ketika VLM sibuk. Hasil disimpan di `.runtime/video-test.json`. Uji browser memakai Chrome yang terpasang di Windows dan memeriksa playback, kotak yang dirender, pembaruan VLM pada hasil YOLO kosong, nomor frame VLM yang terus maju, dan error browser. Hasilnya `.runtime/browser-test.json`, `.runtime/browser-test.png`, dan bukti kotak `.runtime/browser-boxes.png`. Jalankan kedua uji integrasi secara berurutan agar tidak berebut model.

Catatan: angka uji berikut direkam dengan konfigurasi/model sebelumnya dan belum mengukur `model/bestbaseline.pt`.

Hasil uji lokal 27 November 2026 setelah perbaikan: video 23,2 detik menghasilkan 267 frame yang diperiksa (11,51 FPS efektif), median inferensi YOLO 35 ms, median respons VLM 590,2 ms, dan 17 analisis VLM. YOLO tetap memproses 183 frame selama VLM sibuk. Sebanyak 70 frame sampel memiliki deteksi. Angka ini bukan jaminan 50 FPS inferensi; performa berubah mengikuti beban GPU.

Uji browser setelah perbaikan berhasil: 284 respons YOLO dan 22 respons VLM, bounding box terlihat di overlay, hasil VLM mengikuti waktu video sampai 23,0 detik, serta tetap diperbarui pada banyak frame dengan 0 deteksi. Tidak ada error HTTP atau exception JavaScript. Screenshot kotak tersimpan di `.runtime/browser-boxes.png`.

## Interpretasi hasil

Label berasal langsung dari `model/bestbaseline.pt`: `hand-raising`, `read`, `write`, `discuss`, `BowHead`, `TurnHead`, `guide`, `answer`, `On-stage interaction`, `blackboard-writing`, `teacher`, `stand`, `screen`, `blackBoard`. Warna kotak dibedakan menurut kelompok kelas, dan label/confidence mengikuti hasil model. ID kotak adalah nomor deteksi per frame, bukan identitas orang atau ID tracking.

Pada MVI_0004, model ini masih melewatkan banyak perilaku. Memperbesar input ke 1280 mempertahankan lebih banyak detail video potret. Default confidence 0,25 memungkinkan lebih banyak prediksi tampil daripada 0,40, dengan risiko false positive lebih besar. Jumlah kotak bertambah tidak membuktikan akurasi meningkat; slider dapat dipakai untuk eksplorasi tanpa mengganti bobot.

Pada konfigurasi awal (ukuran 640, confidence 0,40), hanya 2 dari 303 frame sampel memiliki deteksi. Mode sinkronisasi lama juga berhenti memperbarui VLM ketika signature kelas/zona tidak berubah. Kedua pengaturan tersebut sudah diperbaiki. Sebagai pembanding, satu gambar validasi Class-Monitoring-4 menghasilkan 2 deteksi `hand-raising`, dengan confidence maksimum 0,86.

Jumlah kelas dan distribusi zona dihitung dari hasil YOLO. Narasi dihasilkan VLM kecil dan dapat keliru. Jika YOLO tidak mendeteksi apa pun, narasi diberi label **visual context only**, dan skor engagement ditampilkan **N/A**. Saat ada deteksi, skor adalah rasio kotak `hand-raising`, `read`, `write`, atau `blackboard-writing` terhadap seluruh kotak; ini heuristik, bukan ukuran engagement yang tervalidasi.

Mode browser/cloud bawaan repositori masih tersedia di Model Adapter, tetapi bukan konfigurasi default lokal ini.
