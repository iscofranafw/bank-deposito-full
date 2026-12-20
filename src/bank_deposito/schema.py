"""Skema dataset Bank Marketing untuk prediksi deposito berjangka."""

NUMERIC_COLUMNS = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = {"duration", "durasi", "lama_telepon", "lama telepon"}

CATEGORIES = {
    "job": {
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown",
    },
    "marital": {"divorced", "married", "single", "unknown"},
    "education": {
        "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
        "professional.course", "university.degree", "unknown",
    },
    "default": {"no", "yes", "unknown"},
    "housing": {"no", "yes", "unknown"},
    "loan": {"no", "yes", "unknown"},
    "contact": {"cellular", "telephone"},
    "month": {"mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"},
    "day_of_week": {"mon", "tue", "wed", "thu", "fri"},
    "poutcome": {"failure", "nonexistent", "success"},
}

# Batas dibuat longgar untuk menolak nilai yang jelas rusak tanpa membuang
# variasi sah dari dataset dan unggahan pengguna.
NUMERIC_RANGES = {
    "age": (10, 120),
    "campaign": (1, 100),
    "pdays": (0, 999),
    "previous": (0, 100),
    "emp.var.rate": (-10, 10),
    "cons.price.idx": (80, 110),
    "cons.conf.idx": (-80, 20),
    "euribor3m": (0, 10),
    "nr.employed": (4000, 6000),
}

COLUMN_ALIASES = {
    "usia": "age",
    "umur": "age",
    "pekerjaan": "job",
    "status_pernikahan": "marital",
    "pernikahan": "marital",
    "pendidikan": "education",
    "gagal_bayar": "default",
    "kredit_rumah": "housing",
    "pinjaman": "loan",
    "kontak": "contact",
    "bulan": "month",
    "hari": "day_of_week",
    "hari_dalam_minggu": "day_of_week",
    "kampanye": "campaign",
    "jumlah_kontak_kampanye": "campaign",
    "hari_sejak_kontak": "pdays",
    "kontak_sebelumnya": "previous",
    "hasil_kampanye_sebelumnya": "poutcome",
    "target": "y",
    "ambil_deposito": "y",
    "deposito": "y",
    "customer_id": "customer_id",
    "id_nasabah": "customer_id",
    "nasabah_id": "customer_id",
}

# Nilai kategori Indonesia yang umum pada unggahan manual.
VALUE_ALIASES = {
    "job": {
        "staf_administrasi": "admin.", "administrasi": "admin.",
        "pekerja_lapangan": "blue-collar", "wiraswasta": "entrepreneur",
        "asisten_rumah_tangga": "housemaid", "manajer": "management",
        "pensiunan": "retired", "pekerja_mandiri": "self-employed",
        "jasa_layanan": "services", "pelajar": "student", "mahasiswa": "student",
        "teknisi": "technician", "belum_bekerja": "unemployed",
        "belum-ada-data": "unknown", "belum_ada_data": "unknown",
        "tidak_diketahui": "unknown", "tidak_tahu": "unknown",
    },
    "marital": {
        "menikah": "married", "lajang": "single", "cerai": "divorced",
        "belum-ada-data": "unknown", "belum_ada_data": "unknown",
        "tidak_diketahui": "unknown", "tidak_tahu": "unknown",
    },
    "education": {
        "sarjana": "university.degree", "sma": "high.school",
        "kursus_profesional": "professional.course",
        "pendidikan_dasar_4_tahun": "basic.4y",
        "pendidikan_dasar_6_tahun": "basic.6y",
        "pendidikan_dasar_9_tahun": "basic.9y",
        "tidak_bisa_membaca_dan_menulis": "illiterate",
        "belum-ada-data": "unknown", "belum_ada_data": "unknown",
        "tidak_diketahui": "unknown", "tidak_tahu": "unknown",
    },
    "default": {
        "tidak": "no", "tidak_ada": "no", "ya": "yes", "ada": "yes",
        "belum-ada-data": "unknown", "belum_ada_data": "unknown",
        "tidak_diketahui": "unknown", "tidak_tahu": "unknown",
    },
    "housing": {
        "tidak": "no", "ya": "yes", "belum-ada-data": "unknown",
        "belum_ada_data": "unknown", "tidak_diketahui": "unknown",
        "tidak_tahu": "unknown",
    },
    "loan": {
        "tidak": "no", "ya": "yes", "belum-ada-data": "unknown",
        "belum_ada_data": "unknown", "tidak_diketahui": "unknown",
        "tidak_tahu": "unknown",
    },
    "contact": {"seluler": "cellular", "telepon": "telephone", "hp": "cellular"},
    "month": {
        "mar": "mar", "maret": "mar", "apr": "apr", "april": "apr",
        "mei": "may", "may": "may", "jun": "jun", "juni": "jun",
        "jul": "jul", "juli": "jul", "agu": "aug", "agustus": "aug",
        "sep": "sep", "september": "sep", "okt": "oct", "oktober": "oct",
        "nov": "nov", "november": "nov", "des": "dec", "desember": "dec",
    },
    "day_of_week": {
        "senin": "mon", "selasa": "tue", "rabu": "wed", "kamis": "thu", "jumat": "fri",
    },
    "poutcome": {
        "gagal": "failure", "tidak_ada": "nonexistent", "belum_pernah": "nonexistent",
        "sukses": "success", "berhasil": "success",
    },
    "y": {"ya": "yes", "tidak": "no", "1": "yes", "0": "no", "true": "yes", "false": "no"},
}
