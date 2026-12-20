import re

from bank_deposito.main import DASHBOARD


FORBIDDEN_VISIBLE_TERMS = [
    "swagger",
    "status sistem",
    "final project",
    "langchain",
    "langgraph",
    "roc auc",
    "precision",
    "recall",
    "chunk",
    "artifact",
    "champion",
    "threshold",
    "leakage",
    "corpus",
    "unknown",
]


def test_dashboard_is_written_for_bank_admins():
    html = DASHBOARD
    lowered = html.casefold()

    assert "Cari nasabah berpotensi deposito" in html
    assert "Untuk administrator bank" in html
    assert "Lihat indikator nasabah" in html
    assert "Penyaringan daftar CSV" in html
    assert "Tanyakan syarat deposito" in html
    assert "Prioritas untuk dihubungi" in html
    assert "Belum menjadi prioritas" in html
    assert "urutan tindak lanjut" in html
    assert "bukan jaminan bahwa nasabah akan mengambil deposito" in html

    for term in FORBIDDEN_VISIBLE_TERMS:
        assert term not in lowered, term
    assert not re.search(r"\brag\b", lowered)
    assert 'href="docs"' not in html
    assert 'href="health"' not in html
    assert "loadMetrics" not in html


def test_dashboard_hides_single_customer_prediction_form():
    html = DASHBOARD

    assert "Periksa peluang nasabah" not in html
    assert 'id="periksa-nasabah"' not in html
    assert 'id="predictForm"' not in html
    assert 'id="predictResult"' not in html
    assert "customerPayload" not in html
    assert "form-admin" not in html
    assert "Data belum tersedia" not in html
    assert "Data ekonomi saat penawaran" not in html
    assert "belum-ada-data" in html


def test_dashboard_csv_flow_is_sorted_and_downloadable():
    html = DASHBOARD

    assert 'href="template-csv"' in html
    assert "Unduh contoh berkas CSV" in html
    assert "19 data wajib" in html
    assert "belum-ada-data" in html
    assert "Kolom lama telepon tidak perlu diisi dan tidak digunakan" in html
    assert "Data diterima" in html
    assert "Berhasil diperiksa" in html
    assert "Prioritas untuk dihubungi" in html
    assert "Perlu diperbaiki" in html
    assert "Urutan tindak lanjut disusun dari peluang tertinggi" in html
    assert "Unduh daftar tindak lanjut" in html
    assert "daftar-prioritas-nasabah.csv" in html
    assert "customer_id" in html
    assert "peluang_persen" in html
    assert "status_prioritas" in html


def test_dashboard_uses_floating_hide_open_assistant():
    html = DASHBOARD

    assert 'id="chatLauncher"' in html
    assert 'class="chat-launcher"' in html
    assert 'aria-expanded="false"' in html
    assert 'aria-controls="chatPanel"' in html
    assert 'id="chatPanel"' in html
    assert 'role="dialog"' in html
    assert 'aria-labelledby="chatTitle"' in html
    assert "hidden>" in html
    assert 'id="chatClose"' in html
    assert "event.key !== 'Escape'" in html
    assert "fetch(apiUrl('agent/ask')" in html
    assert 'id="useCustomer"' not in html
    assert 'data-use-customer="true"' not in html
    assert "customer: null" in html
    assert "Asisten Deposito" in html
    assert "Siap membantu administrator" in html
    assert "Pakai data nasabah dari form" not in html
    assert "Denda pencairan BCA dan CIMB" in html
    assert "Batas penjaminan LPS" in html
    assert "Peluang nasabah dari form" not in html
    assert "Penyaringan daftar CSV" in html
    assert "routeLabels" not in html
    assert "toolLabels" not in html
    assert 'id="agentForm"' not in html
    assert 'id="agentResult"' not in html


def test_dashboard_keeps_assistant_process_detail_behind_the_scenes():
    html = DASHBOARD

    assert "Detail cara asisten bekerja" not in html
    assert "renderAssistantDetail" not in html
    assert "assistant-detail" not in html
    assert "detail-toggle" not in html
    assert "Menghitung kekuatan bukti keterangan resmi sebesar" not in html
    assert "Membandingkan kekuatan bukti dengan batas minimum" not in html
    assert "Keyakinan jawaban" in html
    assert "Sumber resmi" in html
    assert "Riwayat pemeriksaan" in html
    assert "Riwayat percakapan asisten" in html


def test_dashboard_summary_switches_between_example_and_upload():
    html = DASHBOARD

    assert "Dasbor indikator kinerja" in html
    assert "Kinerja pencarian nasabah" in html
    assert "Sumber data: data contoh untuk dasbor" in html
    assert "Sumber data: berkas CSV aktif" in html
    assert 'id="backToExampleDashboard" type="button" hidden' in html
    assert "Kembali ke data contoh" in html
    assert "fetch(apiUrl('dashboard-data'))" in html
    assert "renderDashboard(data.dashboard, data.dashboard_source" in html
    assert "Dasbor telah diperbarui" in html
    assert "Nasabah diperiksa" in html
    assert "Proporsi nasabah prioritas" in html
    assert "Rata-rata peluang" in html
    assert "Perkiraan jumlah nasabah berpotensi" in html
    assert "Sebaran peluang" in html
    assert "column-chart" in html
    assert "Komposisi prioritas" in html
    assert "donut-wrap" in html
    assert "Peluang menurut pekerjaan" in html
    assert "Hasil penawaran sebelumnya" in html
    assert "Peluang menurut status nikah" in html
    assert "Lima peluang tertinggi" in html
    assert 'id="filterJob"' in html
    assert 'id="filterPrevious"' in html
    assert 'id="filterMarital"' in html
    assert 'id="filterBand"' in html
    assert "localStorage" not in html
    assert 'data-page="dashboard"' in html
    assert 'id="saring-csv"' in html
    assert html.index('id="dashboardContent"') < html.index('id="saring-csv"')
    assert 'href="saring-csv"' not in html
    assert 'data-route-link="saring-csv"' not in html
    assert 'href="asisten"' not in html
    assert 'data-route-link="asisten"' not in html

def test_dashboard_has_hamburger_menu_and_customer_detail():
    html = DASHBOARD

    assert 'id="menuButton" class="menu-button"' in html
    assert 'class="hamburger-icon"' in html
    assert 'id="mainMenu" class="menu-drawer"' in html
    assert "Daftar nasabah" in html
    assert "Pilih Semua, Prioritas untuk dihubungi, atau Belum menjadi prioritas" in html
    assert html.count('class="menu-item"') == 5
    assert "Riwayat percakapan asisten" in html
    assert 'id="daftar-tindak-lanjut"' in html
    assert 'data-page="nasabah"' in html
    assert 'href="nasabah?status=prioritas"' in html
    assert html.count('href="nasabah?status=belum-prioritas"') == 0
    assert "item.group_rank" in html
    assert 'href="riwayat-pemeriksaan"' in html
    assert 'href="riwayat-percakapan"' in html
    assert 'href="#saring-csv"' in html
    assert 'data-customer-tab="priority"' in html
    assert 'data-customer-tab="not_priority"' in html
    assert 'id="customerSearch"' in html
    assert 'id="customerModalBackdrop"' in html
    assert "openCustomerDetail" in html
    assert "Saran tindak lanjut" in html
    assert "Profil nasabah" in html
    assert "Kondisi ekonomi pada saat penawaran" in html
    assert "customerListToggle" not in html
    assert "historyToggle" not in html
    assert "chatHistoryToggle" not in html
    assert "⌄" not in html


def test_dashboard_mobile_overflow_guards():
    html = DASHBOARD
    assert "grid-template-columns:minmax(0,1.18fr) minmax(0,.82fr)" in html
    assert "grid-template-columns:repeat(2,minmax(0,1fr))" in html
    assert "grid-template-columns:repeat(3,minmax(0,1fr))" in html
    assert "overflow-x:clip" in html
    assert ".card{min-width:0" in html
    assert "minmax(320px" not in html
