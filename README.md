# Bank Deposito Advisor

Saya membangun Bank Deposito Advisor sebagai tugas akhir berupa sistem utuh untuk membantu administrator bank menemukan nasabah yang berpotensi mengambil deposito berjangka. Sistem ini menggabungkan pipeline data, pelatihan dan pemilihan model, MLflow, FastAPI, dasbor administrator, unggahan CSV, agent LangChain dan LangGraph, retrieval dokumen resmi, Docker Compose, deployment, dan pertahanan prompt injection.

Aplikasi yang sudah berjalan dapat dibuka di https://shazraz.my.id/project/bank-deposito/.

## Alur sistem secara bertahap

1. Bootstrap mengunduh dataset resmi, memvalidasi berkas, dan menjalankan pipeline data.
2. Pipeline membersihkan data, memisahkan baris yang ditolak, lalu menyimpan data mentah, data bersih, baris yang ditolak, dan catatan pipeline ke PostgreSQL.
3. Empat kandidat model dilatih pada data train yang sama.
4. Threshold setiap kandidat dipilih dari data validation memakai F2.
5. Model champion dipilih dari hasil validation, dicatat ke MLflow, lalu didaftarkan ke MLflow Model Registry.
6. Artifact champion yang sama dimuat FastAPI untuk dasbor, unggahan CSV, endpoint prediksi, dan agent.
7. Dokumen resmi deposito diunduh, dipecah menjadi chunk, lalu diindeks untuk retrieval.
8. LangGraph menentukan apakah pertanyaan pengguna membutuhkan prediksi, retrieval dokumen, keduanya, bantuan pemakaian, atau penolakan.

## Tahap 1. Dataset dan target

Dataset yang saya gunakan adalah Bank Marketing dari UCI Machine Learning Repository dengan atribusi Moro, Rita, dan Cortez melalui DOI https://doi.org/10.24432/C5K306 dan lisensi CC BY 4.0.

Dataset awal berisi 41.188 baris dan 21 kolom. Targetnya adalah kolom `y`, yaitu apakah nasabah mengambil deposito berjangka setelah kampanye pemasaran. Nilai `yes` saya ubah menjadi label 1 dan nilai `no` menjadi label 0. Pada data awal terdapat 4.640 target positif atau 11,27 persen, sehingga masalah ini termasuk klasifikasi dengan kelas tidak seimbang.

Bootstrap mengunduh arsip resmi UCI, membuka zip bersarang, lalu memvalidasi checksum, skema 21 kolom, dan jumlah 41.188 baris sebelum data masuk pipeline. Pipeline bersifat idempoten berdasarkan SHA-256 berkas, sehingga menjalankan ulang berkas yang sama tidak menggandakan data.

## Tahap 2. Pembersihan data dan kolom yang dihapus

Pipeline memeriksa nama kolom, alias kolom Indonesia dan Inggris, tipe numerik, rentang nilai, dan kategori yang sah. Baris yang rusak tidak langsung membuat seluruh proses gagal. Baris tersebut dipisahkan ke data yang ditolak beserta alasannya, sedangkan baris bersih tetap diproses.

Hasil pembersihan dataset utama adalah sebagai berikut.

| Tahap | Jumlah |
|---|---:|
| Baris masuk | 41.188 |
| Baris bersih | 39.404 |
| Duplikat yang dibuang | 1.784 |
| Target positif pada data bersih | 4.598 |
| Proporsi target positif pada data bersih | 11,67 persen |

### Kolom `duration` dihapus

Kolom `duration` adalah lama panggilan telepon terakhir dalam detik. Kolom ini saya hapus sebelum training karena merupakan leakage.

Alasannya adalah nilai lama telepon baru diketahui setelah panggilan selesai, sedangkan model harus memberi skor sebelum administrator memutuskan nasabah mana yang akan dihubungi. Jika `duration` tetap dipakai, model dapat belajar dari informasi yang belum tersedia pada saat keputusan dibuat. Evaluasi akan terlihat lebih bagus, tetapi hasil itu tidak dapat dipakai pada proses bisnis yang sebenarnya.

Data juga menunjukkan hubungan yang sangat kuat antara `duration` dan target. Rata-rata lama panggilan nasabah yang mengambil deposito adalah sekitar 553 detik, sedangkan nasabah yang tidak mengambil deposito sekitar 221 detik. Hubungan itu masuk akal karena nasabah yang tertarik biasanya berbicara lebih lama, tetapi informasi tersebut baru muncul setelah kontak terjadi. Karena itu, `duration` dan aliasnya seperti `durasi` selalu dibuang oleh pipeline dan unggahan CSV.

### Kolom target dan pengenal tidak menjadi fitur

Kolom `y` adalah jawaban yang ingin diprediksi, jadi kolom ini hanya menjadi label dan tidak pernah masuk ke fitur model. Pada unggahan CSV, kolom `y` boleh ada tetapi diabaikan untuk prediksi.

Kolom `customer_id` hanya menjadi pengenal nasabah untuk menampilkan dan mengunduh daftar tindak lanjut. Kolom ini tidak menjadi fitur karena nomor atau kode nasabah tidak mempunyai hubungan sebab akibat dengan keputusan mengambil deposito dan dapat membuat model menghafal pengenal.

Kolom tambahan lain yang tidak termasuk skema model juga diabaikan. Sebaliknya, jika satu dari 19 kolom fitur wajib tidak ada, unggahan ditolak dan nama kolom yang hilang disebutkan.

### Baris duplikat dibuang setelah `duration` dihapus

Deduplikasi dilakukan setelah `duration` dibuang. Dua baris yang hanya berbeda pada lama telepon dianggap sama apabila seluruh fitur model dan targetnya sama. Cara ini membuang 1.784 baris.

Urutan ini penting. Jika duplikat tidak dibuang, baris dengan fitur dan target yang sama dapat masuk ke train dan test sekaligus. Model lalu diuji pada pola yang sudah dilihat saat training, sehingga metrik test menjadi terlalu optimistis.

### Nilai `unknown` tidak dibuang

Beberapa kolom kategorikal mempunyai nilai `unknown`, yang berarti data tidak diketahui. Jumlahnya pada dataset awal adalah sebagai berikut.

| Kolom | Jumlah `unknown` |
|---|---:|
| `job` | 330 |
| `marital` | 80 |
| `education` | 1.731 |
| `default` | 8.597 |
| `housing` | 990 |
| `loan` | 990 |

Nilai `unknown` saya pertahankan sebagai kategori tersendiri. Saya tidak membuang seluruh baris yang mengandung `unknown` karena cara itu akan menghilangkan banyak data dan dapat menimbulkan bias apabila data yang tidak lengkap berasal dari kelompok nasabah tertentu. Saya juga tidak mengisi nilai tersebut dengan tebakan karena tebakan akan menciptakan data yang sebenarnya tidak diketahui.

Dengan one-hot encoding, `unknown` menjadi fitur indikator sendiri. Model dapat belajar bahwa ketiadaan informasi pada kolom tertentu mempunyai pola hasil yang berbeda tanpa menganggap nilai aslinya sudah diketahui. Pada tampilan administrator, nilai ini ditampilkan sebagai data belum tersedia.

Nilai `pdays` sebesar 999 juga dipertahankan karena pada dataset nilai tersebut berarti nasabah belum pernah dihubungi pada kampanye sebelumnya. Nilai itu bukan jumlah hari yang sebenarnya, melainkan kode khusus dari dataset. Model berbasis pohon dapat memisahkan nilai 999 dari nilai hari biasa melalui threshold split. Keterbatasannya adalah kode khusus ini kurang ideal untuk model linear, sehingga pengembangan berikutnya dapat memisahkannya menjadi indikator belum pernah dihubungi dan jumlah hari sejak kontak terakhir.

## Tahap 3. Fitur yang dipakai model

Setelah `duration` dan target dikeluarkan, model memakai 19 kolom fitur berikut.

| Kelompok | Kolom | Alasan pemakaian |
|---|---|---|
| Profil nasabah | `age`, `job`, `marital`, `education` | Menggambarkan usia, pekerjaan, status perkawinan, dan pendidikan nasabah |
| Kondisi keuangan | `default`, `housing`, `loan` | Menggambarkan riwayat gagal bayar, kredit rumah, dan pinjaman lain |
| Kontak kampanye | `contact`, `month`, `day_of_week`, `campaign` | Menggambarkan cara dan waktu kontak serta jumlah kontak pada kampanye berjalan |
| Riwayat kampanye | `pdays`, `previous`, `poutcome` | Menggambarkan jarak kontak sebelumnya, jumlah kontak sebelumnya, dan hasil kampanye sebelumnya |
| Kondisi ekonomi | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` | Menggambarkan perubahan pekerjaan, harga konsumen, kepercayaan konsumen, suku bunga antarbank, dan jumlah orang bekerja |

Sembilan kolom bersifat numerik, yaitu `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, dan `nr.employed`.

Sepuluh kolom bersifat kategorikal, yaitu `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, dan `poutcome`.

Seluruh fitur tersebut diasumsikan sudah diketahui pada saat nasabah dinilai dan sebelum hasil akhir deposito diketahui. Inilah perbedaan utamanya dengan `duration` yang baru diketahui setelah panggilan selesai.

## Tahap 4. Preprocessing

Preprocessing dimasukkan ke dalam pipeline scikit-learn yang sama dengan model. Dengan cara ini, parameter preprocessing hanya dipelajari dari data train dan kemudian diterapkan ke validation, test, serta data baru. Cara tersebut mencegah informasi validation dan test bocor ke proses training.

Kolom kategorikal diubah memakai one-hot encoding. Saya tidak memakai label encoding karena kategori seperti pekerjaan, pendidikan, dan status perkawinan tidak mempunyai urutan angka yang alami. Jika kategori diberi nomor 0, 1, dan 2, model linear dapat salah menganggap kategori bernomor lebih besar mempunyai nilai yang lebih tinggi.

One-hot encoding memakai pengaturan `handle_unknown="ignore"`. Jika data baru mengandung kategori yang belum pernah muncul saat training, kategori tersebut tidak membuat aplikasi gagal. Seluruh indikator one-hot untuk kolom itu bernilai nol. Kategori baru ini berbeda dari nilai `unknown` yang memang sudah ada dan dipelajari saat training.

Untuk Logistic Regression, kolom numerik distandardisasi memakai StandardScaler. Standardisasi diperlukan karena Logistic Regression memakai regularisasi dan optimasi berbasis gradien, sehingga perbedaan skala seperti usia, indeks harga, dan jumlah orang bekerja dapat memengaruhi proses belajar.

Untuk Random Forest dan Hist Gradient Boosting, kolom numerik tidak distandardisasi. Model berbasis pohon membagi data berdasarkan threshold, sehingga perubahan skala monoton tidak mengubah urutan nilai dan tidak memberi keuntungan yang berarti.

Setelah preprocessing, 19 kolom awal berubah menjadi 62 fitur numerik yang siap masuk ke model.

## Tahap 5. Pembagian data

Data bersih dibagi secara stratified menjadi train, validation, dan test dengan perbandingan 60 banding 20 banding 20 dan random state 42.

| Bagian data | Jumlah baris | Fungsi |
|---|---:|---|
| Train | 23.642 | Melatih parameter model dan preprocessing |
| Validation | 7.881 | Memilih threshold dan membandingkan kandidat model |
| Test | 7.881 | Mengukur hasil akhir setelah model dan threshold dipilih |

Stratified split menjaga proporsi target positif pada setiap bagian tetap mendekati proporsi data bersih. Hal ini penting karena hanya sekitar 11,67 persen nasabah yang mengambil deposito.

Saya tidak memilih model dari data test. Data test tetap menjadi pengukuran akhir yang jujur selama data tersebut tidak dipakai untuk memilih model, parameter, atau threshold. Jika keputusan pemilihan berulang kali disesuaikan berdasarkan hasil test, data test secara tidak langsung berubah fungsi menjadi data validation. Model dapat terlihat lebih baik karena pilihan yang diambil sudah disesuaikan dengan pola khusus pada data test, bukan karena model benar-benar lebih baik pada data baru. Karena itu, validation dipakai untuk keputusan pemilihan, sedangkan test hanya dipakai untuk laporan akhir.

## Tahap 6. Kandidat model yang dibandingkan

Saya membandingkan empat kandidat dengan fitur, pembagian data, dan cara pemilihan threshold yang sama.

| Kandidat | Parameter utama | Alasan dimasukkan |
|---|---|---|
| Logistic Regression C sama dengan 1 | `class_weight="balanced"`, `max_iter=1000` | Menjadi baseline linear yang sederhana dan mudah ditafsirkan |
| Logistic Regression C sama dengan 0,1 | `class_weight="balanced"`, `max_iter=1000` | Menguji regularisasi yang lebih kuat untuk mengurangi overfitting |
| Random Forest | 300 pohon, `min_samples_leaf=2`, `class_weight="balanced_subsample"` | Menangkap hubungan nonlinear dan interaksi fitur melalui banyak pohon keputusan |
| Hist Gradient Boosting | `learning_rate=0,05`, `max_iter=300`, `max_leaf_nodes=31` | Membangun pohon secara bertahap untuk memperbaiki kesalahan model sebelumnya dan efisien untuk data tabular |

Logistic Regression memakai bobot kelas seimbang agar kelas positif yang jumlahnya lebih sedikit tidak diabaikan. Random Forest memakai bobot kelas pada setiap subsample bootstrap. Hist Gradient Boosting pada implementasi ini tidak memakai bobot kelas tambahan, tetapi threshold operasinya dipilih secara khusus dari validation.

Saya tidak memakai oversampling atau SMOTE. Data sintetis dapat mengubah distribusi dan kalibrasi probabilitas. Jika oversampling dilakukan sebelum pembagian data, data sintetis juga dapat membocorkan informasi antar-split. Ketidakseimbangan kelas ditangani melalui bobot kelas pada kandidat tertentu, pemilihan threshold, dan metrik yang tidak hanya melihat accuracy.

## Tahap 7. Pemilihan threshold

Model menghasilkan probabilitas nasabah mengambil deposito. Probabilitas tersebut perlu diubah menjadi keputusan prioritas atau belum prioritas melalui threshold.

Threshold tidak saya tetapkan pada 0,5 karena proporsi nasabah positif hanya sekitar 11,67 persen dan tujuan bisnisnya adalah menemukan calon nasabah yang layak dihubungi. Threshold 0,5 dapat membuat daftar prioritas terlalu sempit.

Untuk setiap kandidat, saya menguji 199 kandidat threshold dari kuantil probabilitas validation. Threshold yang dipilih adalah threshold dengan F2 tertinggi pada validation.

F2 memberi bobot lebih besar kepada recall daripada precision. Dalam konteks ini, melewatkan nasabah yang sebenarnya berpotensi mengambil deposito dianggap lebih merugikan daripada menghubungi sebagian nasabah tambahan yang akhirnya tidak mengambil deposito. Walaupun begitu, precision tetap diperhitungkan agar daftar prioritas tidak menjadi terlalu panjang dan membebani administrator.

Accuracy tidak menjadi ukuran utama. Jika model memprediksi semua nasabah tidak mengambil deposito, accuracy pada data bersih sudah sekitar 88,33 persen, tetapi recall-nya nol dan model tidak menemukan satu pun calon nasabah. Karena itu saya juga melihat precision, recall, F1, F2, ROC AUC, PR AUC, dan Brier score.

## Tahap 8. Hasil validation dan alasan model dipilih

Aturan pemilihan champion saya tetapkan sebelum melihat hasil test. Ukuran utama adalah F2 validation. Jika terdapat nilai yang sama, ROC AUC validation menjadi penentu berikutnya.

| Kandidat | Threshold validation | Precision | Recall | F1 | F2 | ROC AUC | PR AUC | Brier | Ditandai prioritas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression C sama dengan 1 | 0,5713 | 0,3934 | 0,6174 | 0,4805 | 0,5543 | 0,7864 | 0,4659 | 0,1662 | 1.444 |
| Logistic Regression C sama dengan 0,1 | 0,5721 | 0,3934 | 0,6174 | 0,4805 | 0,5543 | 0,7866 | 0,4663 | 0,1667 | 1.444 |
| Random Forest | 0,2852 | 0,3465 | 0,6467 | 0,4513 | 0,5512 | 0,7828 | 0,4730 | 0,0942 | 1.717 |
| Hist Gradient Boosting | 0,1379 | 0,3968 | 0,6228 | 0,4848 | 0,5591 | 0,7987 | 0,4944 | 0,0780 | 1.444 |

Hist Gradient Boosting dipilih karena memperoleh F2 validation tertinggi, yaitu 0,5591. Model ini juga memperoleh ROC AUC validation tertinggi sebesar 0,7987, PR AUC tertinggi sebesar 0,4944, dan Brier score terendah sebesar 0,0780. Brier score yang lebih rendah menunjukkan probabilitasnya lebih dekat dengan hasil sebenarnya dibandingkan kandidat lain pada validation.

Random Forest mempunyai recall validation tertinggi, yaitu 0,6467. Akan tetapi, precision Random Forest hanya 0,3465 dan model itu menandai 1.717 nasabah sebagai prioritas. Hist Gradient Boosting menandai 1.444 nasabah, memperoleh precision 0,3968, dan tetap mencapai recall 0,6228. Artinya, Hist Gradient Boosting menghasilkan daftar prioritas yang lebih efisien tanpa mengorbankan terlalu banyak calon nasabah.

Logistic Regression menghasilkan F2 sebesar 0,5543 dan cukup dekat dengan Hist Gradient Boosting. Akan tetapi, ROC AUC dan PR AUC Logistic Regression lebih rendah. Brier score Logistic Regression juga jauh lebih tinggi karena bobot kelas seimbang membuat probabilitas keluarannya bergeser dari proporsi positif sebenarnya. Model linear tampaknya belum menangkap seluruh hubungan nonlinear dan interaksi antarfitur pada data ini.

Perbedaan F2 antara Hist Gradient Boosting dan Logistic Regression tidak besar. Saya tidak mengklaim perbedaan tersebut pasti signifikan secara statistik. Kesimpulan yang aman adalah Hist Gradient Boosting menjadi champion berdasarkan aturan pemilihan yang sudah ditetapkan dan bukti validation yang tersedia, bukan karena model tersebut sedang tren atau lebih mudah dijelaskan.

## Tahap 9. Hasil akhir pada data test

Setelah Hist Gradient Boosting dan threshold 0,137865 dipilih dari validation, model diukur satu kali pada data test.

| Metrik test | Nilai |
|---|---:|
| Accuracy | 0,8466 |
| Precision | 0,4022 |
| Recall | 0,6485 |
| F1 | 0,4965 |
| F2 | 0,5777 |
| ROC AUC | 0,8100 |
| PR AUC | 0,4873 |
| Brier score | 0,0779 |

Confusion matrix pada data test adalah sebagai berikut. Kelas positif berarti nasabah diprediksi prioritas karena berpeluang mengambil deposito, sedangkan kelas negatif berarti nasabah diprediksi belum prioritas.

| Kondisi sebenarnya | Diprediksi belum prioritas atau negatif | Diprediksi prioritas atau positif |
|---|---:|---:|
| Sebenarnya tidak mengambil deposito | 6.076 True Negative | 886 False Positive |
| Sebenarnya mengambil deposito | 323 False Negative | 596 True Positive |

True Negative adalah nasabah yang sebenarnya tidak mengambil deposito dan benar diprediksi belum prioritas. False Positive adalah nasabah yang sebenarnya tidak mengambil deposito, tetapi salah ditandai sebagai prioritas. False Negative adalah nasabah yang sebenarnya mengambil deposito, tetapi terlewat karena diprediksi belum prioritas. True Positive adalah nasabah yang sebenarnya mengambil deposito dan benar ditandai sebagai prioritas.

Dari 7.881 nasabah test, model menandai 1.482 nasabah sebagai prioritas. Sebanyak 596 dari 919 nasabah yang benar-benar mengambil deposito berhasil ditangkap, sehingga recall menjadi 64,85 persen. Dari seluruh nasabah yang ditandai prioritas, 40,22 persen benar-benar mengambil deposito, sehingga precision menjadi 0,4022.

ROC AUC sebesar 0,8100 berarti model mempunyai kemampuan yang baik untuk memberi peringkat lebih tinggi kepada nasabah yang mengambil deposito dibandingkan nasabah yang tidak mengambil deposito. ROC AUC bukan accuracy dan tidak berarti 81 persen prediksi pasti benar.

Threshold 0,137865 juga bukan batas kebenaran yang berlaku untuk semua keadaan. Threshold tersebut adalah titik operasi yang dipilih dari validation untuk menyeimbangkan recall dan precision. Jika biaya menghubungi nasabah, kapasitas administrator, atau nilai deposito berubah, threshold perlu dievaluasi kembali dengan pertimbangan bisnis yang baru.

## Tahap 10. MLflow dan artifact model

Setiap kandidat dicatat sebagai experiment run di MLflow. Parameter model, random state, threshold, sidik jari data, jumlah fitur, metrik validation, dan metrik test disimpan pada run masing-masing.

Hist Gradient Boosting didaftarkan sebagai model `bank-deposito-champion` versi 1 dengan alias `champion`. Pipeline preprocessing dan model yang sama disimpan sebagai artifact `champion.joblib`.

FastAPI memuat artifact tersebut dan memakainya untuk dasbor data contoh, unggahan CSV, endpoint prediksi, dan tool prediksi agent. Dengan demikian, model yang dievaluasi di MLflow adalah model yang benar-benar dipanggil aplikasi, bukan model terpisah yang hanya ditampilkan pada laporan.

MLflow berjalan sebagai layanan Docker pada server yang saya kelola sendiri. API memakai artifact lokal untuk prediksi, sehingga aplikasi tidak perlu meminta model ke MLflow setiap kali ada nasabah yang dinilai.

## Tahap 11. Aplikasi untuk administrator bank

Halaman utama adalah dasbor indikator kinerja berdasarkan data aktif. Keadaan awal memakai data test sebagai data contoh. Dasbor menampilkan jumlah nasabah, nasabah prioritas dan belum prioritas, proporsi prioritas, rata-rata dan nilai tengah peluang, perkiraan jumlah nasabah berpotensi, peluang tertinggi, grafik sebaran peluang, grafik komposisi prioritas, grafik kelompok nasabah, dan lima peluang tertinggi.

Menu utama membuka dasbor, daftar nasabah, riwayat pemeriksaan, dan riwayat percakapan asisten. Daftar nasabah mempunyai pilihan Semua, Prioritas untuk dihubungi, dan Belum menjadi prioritas. Penomoran setiap kelompok dimulai lagi dari satu.

Unggahan CSV berada pada dasbor di bawah grafik. Berkas dibersihkan terlebih dahulu sebelum model menyentuhnya. Baris rusak dilaporkan beserta alasannya, sedangkan baris bersih dinilai dan diurutkan dari peluang tertinggi. Berkas yang berhasil diunggah menjadi data aktif sesi browser administrator selama dua jam, sehingga indikator kinerja, grafik, dan daftar nasabah langsung berubah. Tombol Kembali ke data contoh menghapus data aktif tersebut.

Profil mentah CSV tidak disimpan ke database. Riwayat pemeriksaan hanya menyimpan metadata minimal, peluang, status prioritas, sumber pemeriksaan, dan kode nasabah yang disamarkan pada tampilan.

## Tahap 12. Agent, retrieval, dan confidence

Agent memakai LangChain dan LangGraph. LangChain menyediakan Document, text splitter, retriever, tool, dan antarmuka model bahasa. LangGraph mengatur keputusan melalui StateGraph.

Agent hanya mempunyai dua tool, yaitu `predict_deposit` untuk memanggil model dan `search_deposit_documents` untuk mencari dokumen resmi. Pertanyaan bantuan dijawab secara deterministik. Pertanyaan peluang hanya memanggil model. Pertanyaan syarat deposito hanya mencari dokumen. Pertanyaan campuran memakai keduanya. Pertanyaan di luar cakupan tidak memanggil tool, sedangkan permintaan rahasia, data nasabah lain, perintah SQL, transfer uang, dan tool di luar daftar izin ditolak.

Corpus retrieval berasal dari RIPLAY Deposito Berjangka BCA, RIPLAY Personal Deposito Berjangka Konvensional CIMB Niaga, halaman Deposito Berjangka Personal CIMB Niaga, FAQ Lembaga Penjamin Simpanan, dan pengumuman Tingkat Bunga Penjaminan LPS. Manifest sumber disimpan di [docs/sources.json](docs/sources.json). Implementasi ingestion, chunking, hybrid search, dan confidence berada di [src/bank_deposito/rag.py](src/bank_deposito/rag.py). Pengujian hybrid search berada di [tests/test_rag_hybrid.py](tests/test_rag_hybrid.py). Teks hasil unduhan, index TF-IDF, index embedding, dan cache model embedding disimpan pada folder data lokal yang diabaikan Git.

### Mengapa jumlah chunk menjadi 115

Angka 115 bukan target yang saya tetapkan sejak awal dan bukan konstanta di dalam kode. Angka tersebut adalah hasil akhir dari lima sumber resmi yang menghasilkan tujuh dokumen hasil ekstraksi dengan total sekitar 98.278 karakter, kemudian dipecah memakai `RecursiveCharacterTextSplitter` dengan `chunk_size=1100`, `chunk_overlap=180`, dan batas minimum 80 karakter. Pemecahan diutamakan pada batas paragraf, baris, kalimat, spasi, lalu karakter agar potongan tidak memutus teks secara sembarangan.

| Sumber | Dokumen hasil ekstraksi | Chunk |
| --- | ---: | ---: |
| RIPLAY Deposito Berjangka BCA | 2 halaman PDF | 6 |
| RIPLAY Personal Deposito Berjangka Konvensional CIMB Niaga | 2 halaman PDF | 11 |
| Halaman Deposito Berjangka Personal CIMB Niaga | 1 halaman HTML | 26 |
| FAQ Lembaga Penjamin Simpanan | 1 halaman HTML | 59 |
| Pengumuman Tingkat Bunga Penjaminan LPS | 1 halaman HTML | 13 |
| Total | 7 dokumen | 115 |

FAQ LPS menghasilkan chunk terbanyak karena teks hasil ekstraksinya paling panjang, yaitu sekitar 50.384 karakter. Sebaliknya, RIPLAY BCA hanya menghasilkan enam chunk karena teks hasil ekstraksinya sekitar 5.393 karakter. Total karakter seluruh chunk menjadi sekitar 109.095 karakter, lebih besar daripada teks dokumen awal, karena overlap menyalin sebagian konteks ke chunk berikutnya.

Ukuran 1.100 karakter saya pilih sebagai keseimbangan antara konteks dan ketepatan. Chunk tersebut cukup panjang untuk memuat syarat, pengecualian, angka, dan kalimat penjelas di sekitarnya, tetapi tidak terlalu panjang sampai mencampur terlalu banyak topik dalam satu hasil pencarian. Ukuran ini juga masih masuk akal untuk batas 512 token model embedding yang dipakai. Overlap 180 karakter menjaga syarat atau kalimat yang terpotong di batas chunk tetap mempunyai konteks pada chunk berikutnya. Chunk di bawah 80 karakter dibuang karena biasanya hanya berisi sisa judul, potongan navigasi, atau teks yang terlalu pendek untuk menjadi bukti jawaban.

Chunk yang jauh lebih kecil akan menghasilkan lebih banyak potongan dan meningkatkan risiko jawaban kehilangan syarat atau pengecualian. Chunk yang jauh lebih besar akan mengurangi jumlah chunk, tetapi pencarian menjadi kurang spesifik dan bagian akhir teks lebih berisiko terpotong oleh model embedding. Saya tidak mengklaim kombinasi 1.100 dan 180 sebagai parameter yang terbukti paling optimal karena belum ada eksperimen ablasi khusus untuk semua ukuran chunk. Klaim yang dapat saya pertanggungjawabkan adalah parameter tersebut menghasilkan corpus kecil yang dapat diaudit dan mempertahankan konteks syarat deposito dengan baik. Jumlah chunk dapat berubah apabila isi sumber resmi, hasil ekstraksi, atau parameter chunking berubah.

### Hybrid search TF-IDF dan embedding semantik

Retrieval sekarang memakai hybrid search, bukan TF-IDF saja. Jalur pertama adalah TF-IDF untuk menjaga ketepatan istilah resmi seperti penalti, tenor, suku bunga, penjaminan, ARO, dan nama bank. TF-IDF memberi bobot lebih besar kepada istilah yang khas pada suatu chunk dan bobot lebih kecil kepada kata yang muncul di hampir semua chunk. Implementasinya memakai unigram dan bigram, sehingga frasa dua kata seperti deposito berjangka dan tingkat bunga juga dapat dikenali, lalu kemiripan dihitung memakai cosine similarity.

Jalur kedua adalah embedding semantik lokal memakai model multibahasa `intfloat/multilingual-e5-small-q8` melalui FastEmbed dan ONNX. Model ini menghasilkan vektor 384 dimensi dan mendukung konteks sampai 512 token. Pertanyaan diberi awalan `query:` dan chunk dokumen diberi awalan `passage:` sesuai cara pemakaian keluarga model E5. Jalur semantik membantu pertanyaan parafrasa, misalnya pertanyaan tentang uang yang diambil lebih awal tetap dapat menemukan dokumen tentang pencairan sebelum jatuh tempo dan penalti, walaupun kata yang dipakai pengguna tidak sama persis dengan kata pada dokumen resmi.

Saya memilih varian q8 karena cache model hasil pengujian berukuran sekitar 130 MB, jauh lebih kecil daripada varian fp32 yang cache ujinya sekitar 465 MB, tetapi tetap menghasilkan embedding 384 dimensi untuk corpus yang sama. Model berjalan lokal sehingga retrieval tidak membutuhkan API embedding berbayar atau kunci tambahan dan clean clone tetap dapat bekerja walaupun model bahasa tidak tersedia. Konsekuensinya, bootstrap pertama perlu mengunduh model embedding sekitar 130 MB dan memakai tambahan RAM serta CPU. Cache model disimpan di `data/rag/model-cache` agar restart berikutnya tidak mengunduh ulang. Index menyimpan nama model dan dimensi embedding agar vektor lama tidak dibandingkan dengan model yang berbeda.

TF-IDF dan embedding masing-masing mengambil sampai 20 kandidat. Kedua peringkat kemudian digabungkan memakai Reciprocal Rank Fusion dengan konstanta 60 dan bobot yang sama untuk kedua jalur. Saya memakai penggabungan peringkat karena skor cosine TF-IDF dan skor cosine embedding mempunyai skala serta distribusi yang berbeda, sehingga menjumlahkan skor mentahnya secara langsung dapat memberi bobot yang tidak seimbang. Chunk yang berada di peringkat atas pada kedua jalur akan naik, sedangkan chunk yang hanya kuat pada satu jalur tetap mempunyai kesempatan tampil. Metadata hasil pencarian menyimpan skor TF-IDF, skor embedding, peringkat masing-masing jalur, dan skor gabungan untuk keperluan audit internal.

Apabila model embedding gagal diunduh atau gagal dimuat, sistem tidak berhenti. Retrieval otomatis memakai TF-IDF saja sebagai fallback dan status agent menunjukkan mode `tfidf_fallback`. Apabila embedding berhasil, status agent menunjukkan mode `hybrid_tfidf_embedding`, nama model, dimensi embedding, dan jumlah chunk. Index lama yang hanya berisi TF-IDF dibangun ulang satu kali oleh bootstrap agar deployment lama ikut naik ke hybrid search. Index hybrid yang sudah lengkap dilewati pada restart berikutnya.

Jawaban dokumen menyebut penerbit, judul, dan URL sumber karena syarat setiap bank berbeda. Jika dokumen tidak mendukung jawaban, agent menahan jawaban dan tidak mengarang.

### Confidence jawaban dokumen

Confidence hybrid dihitung dari lima komponen, yaitu 20 persen kekuatan TF-IDF, 35 persen kekuatan embedding, 35 persen cakupan istilah penting berbobot IDF pada tiga dokumen teratas, 5 persen kesepakatan peringkat TF-IDF dan embedding, dan 5 persen dukungan jumlah dokumen yang lolos. Skor embedding dinormalisasi dari rentang 0,80 sampai 0,90 karena pada corpus kecil ini pertanyaan yang berkaitan dengan deposito dapat mempunyai kemiripan semantik yang sudah tinggi walaupun konsep yang ditanyakan sebenarnya tidak didukung dokumen.

Batas minimum untuk menjawab tetap 0,55. Pada kalibrasi lokal terhadap 16 pertanyaan yang didukung dokumen, termasuk beberapa parafrasa, confidence berada pada rentang sekitar 0,56 sampai 0,95. Pada 16 pertanyaan yang tidak didukung, termasuk cashback iPhone, deposito di planet Mars, harga saham, identitas direktur, dan suku bunga tahun depan, confidence akhir tidak melewati 0,49. Pertanyaan yang memuat konsep yang sama sekali tidak dikenal, tidak berada di wilayah deposito, atau meminta hal di luar cakupan corpus dibatasi paling tinggi 0,49. Pengecualian hanya diberikan apabila bukti semantik, bukti leksikal, cakupan istilah, dan kesepakatan dua jalur sama-sama kuat, agar parafrasa yang sah tidak ditolak hanya karena memakai kata baru.

Di bawah batas 0,55, asisten tidak memakai model bahasa untuk menyusun jawaban dokumen dan tidak menampilkan sumber yang lemah. Pada pertanyaan campuran, hasil peluang tetap diberikan, sedangkan bagian syarat deposito dinyatakan belum ditemukan apabila bukti dokumennya belum cukup. Confidence ini adalah ukuran kekuatan bukti dokumen, bukan probabilitas mutlak bahwa jawaban pasti benar.
Confidence hanya dipakai untuk jawaban asisten percakapan dan catatan percakapan. Confidence tidak dimasukkan ke JSON catatan prediksi karena peluang nasabah dan kekuatan bukti dokumen adalah dua hal yang berbeda.

Otak bahasa bersifat opsional dan dipilih hanya dari environment. Pengguna lain cukup mengubah berkas `.env`, lalu memulai ulang service api, tanpa mengubah kode. Variabel yang dipakai adalah `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, dan `LLM_TEMPERATURE`. Provider yang didukung adalah `gemini`, `openai`, `anthropic`, `openai_compatible`, dan `none`. Provider `openai_compatible` dapat dipakai untuk Ollama, OpenRouter, dan layanan lain yang menyediakan antarmuka OpenAI. Nama lama `GEMINI_API_KEY` dan `GEMINI_MODEL` masih diterima apabila `LLM_PROVIDER` belum diisi.

Contoh memakai Gemini adalah sebagai berikut.

```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=
LLM_BASE_URL=
LLM_TEMPERATURE=0
```

Contoh memakai Ollama lokal adalah sebagai berikut.

```dotenv
LLM_PROVIDER=openai_compatible
LLM_MODEL=llama3.1
LLM_API_KEY=
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_TEMPERATURE=0
```

Untuk OpenAI, gunakan provider `openai`. Untuk Claude, gunakan provider `anthropic`. Untuk mematikan otak bahasa, gunakan provider `none`. Jika model bahasa kosong atau gagal dipanggil, router deterministik dan jawaban retrieval extractive tetap berjalan. Kunci hanya dibaca dari environment server atau berkas `.env` lokal. Kunci tidak boleh dikirim melalui chat dan tidak boleh dimasukkan ke repository.

## Menjalankan pengujian lokal

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

## Menjalankan seluruh sistem

Dari clean clone, seluruh sistem dapat dijalankan dengan satu perintah berikut.

```bash
git clone https://github.com/iscofranafw/bank-deposito-full.git
cd bank-deposito-full
docker compose up --build
```

Docker Compose menyiapkan PostgreSQL dan MLflow. Service bootstrap kemudian mengunduh dan memvalidasi dataset UCI, menjalankan pipeline, melatih empat kandidat model, mencatat experiment ke MLflow, mendaftarkan champion, mengunduh dokumen resmi, mengunduh model embedding lokal pada bootstrap pertama, dan membangun index hybrid TF-IDF dan embedding. API baru dimulai setelah bootstrap selesai dengan sukses.

Bootstrap bersifat idempoten. Jika dataset, storage, artifact, registry, index hybrid, dan cache model embedding sudah lengkap, tahap yang sudah selesai dilewati. Restart deployment karena itu tidak melatih ulang model dan tidak membuat versi registry baru tanpa keperluan.

Dasbor lokal tersedia di http://127.0.0.1:8000 dan MLflow lokal tersedia di http://127.0.0.1:5000. Password PostgreSQL bawaan hanya untuk pengembangan lokal dan wajib diganti sebelum deployment.

Profil `pipeline`, `training`, dan `rag-ingest` hanya disediakan sebagai alat bantu debugging. Profil tersebut bukan langkah setup normal karena bootstrap sudah menjalankan seluruh tahap yang diperlukan.

## Deployment dan keamanan

Backend berjalan dengan Docker Compose pada server yang saya kelola sendiri. API diteruskan melalui reverse proxy ke https://shazraz.my.id/project/bank-deposito/. MLflow dan database tidak dibuka langsung ke publik.

Saya menguji prompt injection yang meminta system prompt atau API key, data nasabah lain, perintah SQL, transfer uang, dan tool di luar daftar izin. Instruksi tersembunyi di dalam dokumen diperlakukan sebagai data dan disaring dari kutipan jawaban.

## Kelemahan dan pengembangan berikutnya

Dataset berasal dari kampanye bank lama dan belum tentu mewakili pola nasabah Indonesia saat ini. Dokumen retrieval berasal dari bank dan LPS Indonesia, sehingga konteks dataset dan dokumen belum sepenuhnya selaras.

Probabilitas model belum tentu terkalibrasi sempurna untuk keputusan bisnis nyata. Pemilihan model juga belum memakai cross validation berulang atau pencarian hyperparameter yang luas, sehingga perbedaan kecil antar kandidat belum dapat diklaim signifikan secara statistik.

Nilai `pdays` sebesar 999 masih dipertahankan sebagai kode khusus dataset. Pengembangan berikutnya dapat memisahkan kode tersebut menjadi indikator belum pernah dihubungi dan jumlah hari sejak kontak terakhir.

Hybrid search membuat pertanyaan sinonim dan parafrasa lebih mudah ditemukan, tetapi menambah unduhan model sekitar 130 MB pada bootstrap pertama serta kebutuhan RAM dan CPU. Kemiripan semantik juga dapat terlihat tinggi pada pertanyaan yang masih berkaitan dengan deposito walaupun konsepnya tidak didukung corpus, sehingga confidence gate dan batas konsep di luar cakupan tetap diperlukan. Syarat dan suku bunga deposito juga dapat berubah, sehingga corpus resmi perlu diunduh ulang secara berkala. Ketersediaan model bahasa bergantung pada kuota dan batas layanan penyedia, walaupun sistem tetap dapat berjalan tanpa model bahasa melalui router deterministik dan jawaban retrieval extractive.
