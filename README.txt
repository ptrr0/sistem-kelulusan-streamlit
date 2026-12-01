# Sistem Prediksi Kelulusan Mahasiswa

Aplikasi pembelajaran AI menggunakan Python, Streamlit, dan Decision Tree.

## Isi folder
- `app.py`: kode aplikasi.
- `dataset_kelulusan_contoh.csv`: 200 baris data sintetis untuk demonstrasi.
- `requirements.txt`: daftar library.

## Cara menjalankan
1. Instal Python (disarankan Python 3.10 atau lebih baru).
2. Buka terminal pada folder proyek.
3. Buat virtual environment (opsional tetapi disarankan):
   - Windows: `py -m venv .venv`
   - Aktifkan: `.venv\\Scripts\\activate`
4. Instal library:
   `pip install -r requirements.txt`
5. Jalankan:
   `streamlit run app.py`
6. Browser akan membuka aplikasi Streamlit. Jika tidak, buka alamat lokal yang ditampilkan terminal.

## Format dataset CSV
Wajib memiliki kolom:
- `kehadiran`
- `nilai_tugas`
- `nilai_uts`
- `nilai_uas`
- `status_kelulusan`

Contoh label: `Lulus` dan `Tidak Lulus`.

## Catatan penting
Dataset bawaan adalah data sintetis buatan untuk latihan, bukan rekam akademik nyata. Label contoh dibuat menggunakan aturan ilustratif dan sedikit variasi acak. Karena itu, akurasi pada dataset ini tidak boleh dianggap sebagai bukti bahwa model sudah layak digunakan untuk keputusan kelulusan sungguhan.

Untuk proyek akhir yang lebih kuat, gunakan data historis yang diizinkan, hapus identitas pribadi, pastikan label kelulusan benar, lalu evaluasi model pada data uji. Jelaskan sumber data, izin penggunaan, dan keterbatasannya dalam laporan.
