import json
from pathlib import Path

import keras
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ==========================================
# 1. KONFIGURASI
# ==========================================
st.set_page_config(page_title="LENSA - Skrining Mata", page_icon="👁️", layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "model_lensa_final.keras"
LABEL_PATH = BASE_DIR / "model" / "label_map.json"
IMG_SIZE = (224, 224)
THRESHOLD = 0.6  # di bawah ini model dianggap kurang yakin

# Nama tampilan & warna tiap kategori (dicocokkan lewat kata kunci pada nama folder kelas)
KATEGORI = {
    "sehat": ("Mata Sehat", "#DDEFEA", "#25423F"),
    "katarak": ("Katarak", "#E6E9F5", "#2B3355"),
    "konj": ("Konjungtivitis", "#FBE4DA", "#5A2C1A"),
    "eyelid": ("Eyelid", "#FCEFC9", "#4F3B0A"),
}


def info_kelas(nama):
    for kunci, (tampil, bg, fg) in KATEGORI.items():
        if kunci in nama.lower():
            return tampil, bg, fg
    return nama.title(), "#EEEAE0", "#0F2A3A"


# ==========================================
# 2. TAMPILAN (CSS)
# ==========================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=DM+Sans:wght@400;500;700&display=swap');

#MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none !important;}
.stApp {background:#F6F4EF;}
html, body, [class*="css"], .stApp, p, li, label, span, div {font-family:'DM Sans',sans-serif;}
.block-container {max-width:1160px; padding-top:1.2rem; padding-bottom:3rem;}
h1,h2,h3 {font-family:'Bricolage Grotesque',sans-serif !important; color:#0F2A3A; letter-spacing:-0.5px;}

.brand {display:flex; align-items:center; gap:10px; padding:6px 0;}
.brand span {font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:26px; color:#0F2A3A; letter-spacing:.5px;}

/* menu atas (radio horizontal dibuat seperti tombol pil) */
div[role="radiogroup"] {gap:8px; justify-content:flex-end;}
div[role="radiogroup"] label {background:#fff; border:1.5px solid #E2DED3; padding:8px 18px; border-radius:999px; cursor:pointer;}
div[role="radiogroup"] label > div:first-child {display:none;}
div[role="radiogroup"] label p {font-weight:700; color:#3F4E5C; margin:0;}
div[role="radiogroup"] label:has(input:checked) {background:#0F2A3A; border-color:#0F2A3A;}
div[role="radiogroup"] label:has(input:checked) p {color:#fff;}

.hero-title {font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:60px; line-height:1.05; letter-spacing:-1.5px; color:#0F2A3A; margin:18px 0 16px;}
.hero-sub {font-size:19px; line-height:1.6; color:#3F4E5C; max-width:520px;}
.chip {display:inline-block; background:#DDEFEA; color:#0B5D58; font-weight:700; font-size:14px; padding:8px 14px; border-radius:999px;}
.hero-art {background:#0F2A3A; border-radius:32px; padding:34px; display:flex; align-items:center; justify-content:center;}

.card {background:#fff; border-radius:22px; padding:26px; height:100%;}
.step-num {font-family:'Bricolage Grotesque',sans-serif; font-size:42px; font-weight:800; color:#0E7C7B;}
.card h4 {margin:6px 0 8px; font-size:20px; color:#0F2A3A; font-weight:700;}
.card p {margin:0; color:#3F4E5C; line-height:1.6; font-size:15.5px;}
.kat {border-radius:22px; padding:24px; min-height:150px;}
.kat h4 {margin:0 0 8px; font-size:20px; font-weight:700;}
.kat p {margin:0; font-size:15px; line-height:1.55;}

.result-card {background:#fff; border-radius:28px; padding:28px;}
.result-label {font-size:15px; color:#3F4E5C;}
.result-big {font-family:'Bricolage Grotesque',sans-serif; font-size:48px; font-weight:800; letter-spacing:-1px; color:#0F2A3A; line-height:1.1;}
.result-score {font-size:17px; color:#0B5D58; font-weight:700; margin-bottom:14px;}
.bar-row {margin-bottom:14px;}
.bar-top {display:flex; justify-content:space-between; font-size:15px; color:#0F2A3A; margin-bottom:6px;}
.bar-bg {height:10px; background:#EEEAE0; border-radius:99px;}
.bar-fg {height:10px; border-radius:99px;}
.note {background:#FCEFC9; color:#4F3B0A; border-radius:16px; padding:14px 18px; font-size:14px; line-height:1.55; margin-top:6px;}
.warn {background:#FBE4DA; color:#5A2C1A; border-radius:16px; padding:14px 18px; font-size:14.5px; line-height:1.55; margin-bottom:14px;}
.disclaimer {background:#0F2A3A; color:#EAF1F5; border-radius:22px; padding:24px 30px; line-height:1.6; margin-top:34px;}
.disclaimer b {color:#F2B544;}
.empty {background:#fff; border-radius:28px; padding:40px 28px; text-align:center; color:#3F4E5C; border:2px dashed #D8D4CA;}

/* tombol utama */
div.stButton > button {background:#0E7C7B; color:#fff; border:none; border-radius:14px; height:52px; font-weight:700; font-size:17px;}
div.stButton > button:hover {background:#0B5D58; color:#fff;}
[data-testid="stFileUploader"] section {background:#fff; border-radius:18px; border:2px dashed #CFCABD;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s):
    """Rapikan HTML supaya tidak dianggap blok kode oleh markdown."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


LOGO = """<svg width="36" height="36" viewBox="0 0 34 34"><circle cx="17" cy="17" r="16" fill="#0F2A3A"/>
<circle cx="17" cy="17" r="8" fill="#2BB3A8"/><circle cx="17" cy="17" r="3.5" fill="#0F2A3A"/>
<circle cx="20" cy="14" r="1.4" fill="#fff"/></svg>"""

HERO_SVG = """<svg viewBox="0 0 400 300" width="100%"><path d="M20 150C90 50 310 50 380 150C310 250 90 250 20 150Z" fill="#F6F4EF"/>
<circle cx="200" cy="150" r="78" fill="#0E7C7B"/><circle cx="200" cy="150" r="58" fill="none" stroke="#2BB3A8" stroke-width="3"/>
<circle cx="200" cy="150" r="42" fill="none" stroke="#2BB3A8" stroke-width="2" opacity=".6"/>
<circle cx="200" cy="150" r="28" fill="#0F2A3A"/><circle cx="216" cy="134" r="8" fill="#fff"/>
<g stroke="#F2B544" stroke-width="5" fill="none" stroke-linecap="round"><path d="M40 60V34H66"/><path d="M360 60V34H334"/>
<path d="M40 240V266H66"/><path d="M360 240V266H334"/></g></svg>"""

# ==========================================
# 3. LOAD MODEL & LABEL
# ==========================================
# Patch: abaikan 'quantization_config' dari versi Keras yang lebih baru
_original_from_config = keras.layers.Layer.from_config.__func__


@classmethod
def _patched_from_config(cls, config):
    config.pop("quantization_config", None)
    return _original_from_config(cls, config)


keras.layers.Layer.from_config = _patched_from_config


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABEL_PATH, "r") as f:
        label_map = json.load(f)
    class_names = sorted(label_map.keys(), key=lambda x: label_map[x])
    return model, class_names


try:
    model, class_names = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# ==========================================
# 4. PREDIKSI
# ==========================================
def predict_eye(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(image, dtype=np.float32), axis=0)  # tanpa /255, sudah ada di dalam model
    return model.predict(arr, verbose=0)[0]


# ==========================================
# 5. NAVIGASI ATAS
# ==========================================
PAGES = ["Beranda", "Tentang", "Skrining"]
if "page" not in st.session_state:
    st.session_state.page = "Beranda"


def go_skrining():
    st.session_state.page = "Skrining"


c1, c2 = st.columns([1, 1.4])
with c1:
    html(f'<div class="brand">{LOGO}<span>LENSA</span></div>')
with c2:
    st.radio("Menu", PAGES, key="page", horizontal=True, label_visibility="collapsed")

page = st.session_state.page

# ==========================================
# 6. BERANDA
# ==========================================
if page == "Beranda":
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        html('<span class="chip">Project Data Mining · CNN MobileNetV2</span>')
        html('<div class="hero-title">Melihat lebih awal, peduli lebih dalam.</div>')
        html('<div class="hero-sub">Unggah foto mata, dan LENSA akan menebak apakah mata Anda tampak sehat, atau ada kemungkinan mengarah ke katarak, '
             'konjungtivitis, atau kelainan kelopak mata. Hasilnya keluar dalam hitungan detik.</div>')
        st.write("")
        st.button("Mulai Skrining", on_click=go_skrining)
    with right:
        html(f'<div class="hero-art">{HERO_SVG}</div>')

    st.write("")
    st.markdown("## Tiga langkah, tanpa ribet")
    s1, s2, s3 = st.columns(3, gap="medium")
    langkah = [
        ("01", "Unggah foto", "Pilih foto mata dari galeri, atau ambil langsung lewat kamera."),
        ("02", "Model menganalisis", "CNN membandingkan pola pada gambar dengan contoh yang pernah dipelajarinya."),
        ("03", "Lihat hasilnya", "Kelas tebakan beserta skor tiap kategori, lengkap dengan catatan jika model kurang yakin."),
    ]
    for col, (n, judul, isi) in zip((s1, s2, s3), langkah):
        with col:
            html(f'<div class="card"><div class="step-num">{n}</div><h4>{judul}</h4><p>{isi}</p></div>')

    st.write("")
    st.markdown("## Kategori yang dikenali")
    deskripsi = {
        "sehat": "Tidak tampak tanda kelainan pada citra.",
        "katarak": "Lensa tampak keruh, pupil berwarna keputihan.",
        "konj": "Bagian putih mata tampak merah dan meradang.",
        "eyelid": "Kelainan pada kelopak mata.",
    }
    cols = st.columns(4, gap="medium")
    for col, (kunci, (tampil, bg, fg)) in zip(cols, KATEGORI.items()):
        with col:
            html(f'<div class="kat" style="background:{bg};color:{fg}"><h4>{tampil}</h4><p>{deskripsi[kunci]}</p></div>')

# ==========================================
# 7. TENTANG
# ==========================================
elif page == "Tentang":
    st.markdown("# Tentang LENSA")
    st.write(
        "LENSA (Layanan Evaluasi Netra untuk Skrining Awal) adalah proyek UAS Data Mining kelompok kami. "
        "Sistem ini memakai Convolutional Neural Network dengan arsitektur MobileNetV2 "
        "untuk mengklasifikasikan citra mata ke dalam empat kategori."
    )
    a, b = st.columns(2, gap="medium")
    with a:
        html("""<div class="card"><h4>Teknologi</h4><p>
        Convolutional Neural Network (CNN)<br>MobileNetV2 (Transfer Learning)<br>
        TensorFlow / Keras<br>Python<br>Streamlit</p></div>""")
    with b:
        kategori_html = "<br>".join(info_kelas(n)[0] for n in class_names)
        html(f'<div class="card"><h4>Kategori klasifikasi</h4><p>{kategori_html}</p></div>')
    st.write("")
    html('<div class="card"><h4>Tim Pengembang</h4><p><h4>FIRNALIA AMANDA - RAHMATIA - ZIKRA RAHMADANI</h4></p></div>')

# ==========================================
# 8. SKRINING
# ==========================================
else:
    st.markdown("# Skrining Citra Mata")
    st.write("Gunakan foto mata yang jelas, terang, dan dekat.")

    kiri, kanan = st.columns(2, gap="large")

    with kiri:
        sumber = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True,
                          label_visibility="collapsed", key="sumber")
        if sumber == "Upload file":
            file = st.file_uploader("Pilih gambar mata", type=["jpg", "jpeg", "png"])
        else:
            file = st.camera_input("Ambil foto mata")

        image = None
        if file is not None:
            try:
                image = Image.open(file).convert("RGB")
                st.image(image, use_container_width=True)
            except Exception as e:
                st.error(f"Gambar gagal diproses: {e}")
        klik = st.button("Mulai Klasifikasi", disabled=image is None)

    with kanan:
        if image is not None and klik:
            with st.spinner("Model sedang menganalisis gambar..."):
                prob = predict_eye(image)

            urut = np.argsort(prob)[::-1]
            top = int(urut[0])
            nama_top = info_kelas(class_names[top])[0]

            baris = ""
            for i in urut:
                nama, _, _ = info_kelas(class_names[i])
                p = float(prob[i]) * 100
                warna = "#0E7C7B" if i == top else "#9DB4BD"
                baris += (f'<div class="bar-row"><div class="bar-top"><span>{nama}</span><b>{p:.1f}%</b></div>'
                          f'<div class="bar-bg"><div class="bar-fg" style="width:{max(p, 1):.1f}%;background:{warna}"></div></div></div>')

            peringatan = ""
            if prob[top] < THRESHOLD:
                peringatan = ('<div class="warn">Keyakinan model rendah, hasil ini sebaiknya tidak dijadikan acuan. '
                              'Coba foto yang lebih jelas dan terang.</div>')

            html(f"""<div class="result-card">
            {peringatan}
            <div class="result-label">Tebakan model</div>
            <div class="result-big">{nama_top}</div>
            <div class="result-score">Skor model {prob[top] * 100:.1f}%</div>
            {baris}
            <div class="note">Skor adalah keluaran model, bukan probabilitas diagnosis medis yang tervalidasi.</div>
            </div>""")
        else:
            html('<div class="empty">Hasil klasifikasi akan muncul di sini setelah kamu mengunggah gambar '
                 'dan menekan tombol <b>Mulai Klasifikasi</b>.</div>')

    html("""<div class="disclaimer"><b>Perlu diingat.</b> LENSA adalah sistem demonstrasi klasifikasi citra berbasis Artificial Intelligence. Hasilnya bukan diagnosis medis, tidak memastikan keberadaan penyakit, dan tidak menggantikan pemeriksaan dokter mata.</div>""")