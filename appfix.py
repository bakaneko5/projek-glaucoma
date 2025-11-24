import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image, ImageOps
import numpy as np

# ----------------------------------------------------------------------------------
# 1. KONFIGURASI HALAMAN & CSS (TAMPILAN DIPERBAIKI)
# ----------------------------------------------------------------------------------
st.set_page_config(
    page_title="Deteksi Glaukoma AI",
    page_icon="👁️",
    layout="wide", 
    initial_sidebar_state="collapsed"
)

# CSS Custom untuk Navbar Minimalis (Mirip Foto Kedua)
st.markdown("""
<style>
    /* 1. Main Background - Hitam Elegan */
    .stApp {
        background-color: #121212;
        color: #FFFFFF;
    }

    /* 2. Menghilangkan Garis Merah Default Streamlit di atas Tabs */
    .stTabs {
        background-color: transparent;
    }

    /* 3. Container Tab (Baris menu) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 40px; /* JARAK ANTAR MENU (Membuat renggang) */
        background-color: transparent; /* Hilangkan background kotak */
        padding-bottom: 10px;
        margin-bottom: 20px;
        border-bottom: 1px solid #333; /* Garis tipis pemisah di bawah menu */
    }

    /* 4. Tab Item (Menu Tidak Aktif) */
    .stTabs [data-baseweb="tab"] {
        height: auto;
        background-color: transparent !important; /* Transparan total */
        border: none !important; /* Hilangkan border kotak */
        color: #6E6E6E; /* Warna Abu-abu Redup (Tidak Norak) */
        font-size: 18px;
        font-weight: 600;
        padding: 10px 0px; /* Padding atas bawah saja */
    }

    /* 5. Tab Hover (Saat mouse diarahkan) */
    .stTabs [data-baseweb="tab"]:hover {
        color: #AAAAAA; /* Sedikit lebih terang saat hover */
    }

    /* 6. Active Tab (Menu yang Sedang Dipilih) */
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: transparent !important;
        color: #00ADB5 !important; /* WARNA CYAN (Sesuai request) */
        border-bottom: 3px solid #00ADB5 !important; /* Garis bawah Cyan */
    }

    /* --- Styling untuk Konten Lain (Cards, Buttons) --- */
    
    /* Custom Cards */
    .feature-card {
        background-color: #1E1E1E;
        border-radius: 12px;
        padding: 25px;
        text-align: center;
        border: 1px solid #2d2d2d;
        height: 100%;
        transition: transform 0.2s;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        border-color: #00ADB5;
    }
    
    /* Warning Box */
    .warning-box {
        background-color: #1E1E1E;
        border-left: 4px solid #FF6B6B;
        padding: 20px;
        border-radius: 8px;
        color: #E0E0E0;
    }
    
    /* Titles */
    h1, h2, h3, h4 {
        color: #FAFAFA;
        font-family: 'Segoe UI', sans-serif;
    }
    
    /* Buttons */
    .stButton button {
        background-color: #00ADB5;
        color: #121212;
        border-radius: 8px;
        border: none;
        padding: 12px 24px;
        font-weight: bold;
        font-size: 16px;
    }
    .stButton button:hover {
        background-color: #00FFF5;
        color: #000;
    }
    
    /* Progress Bar Custom */
    .stProgress > div > div > div > div {
        background-color: #00ADB5;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------------
# 2. LOGIKA MODEL
# ----------------------------------------------------------------------------------
@st.cache_resource
def load_reconstructed_model():
    # GANTI SESUAI NAMA FILE ANDA
    model_filename = 'efficientnet_weighted_model(71%).keras' 
    try:
        img_augmentation = models.Sequential(
            [layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1)],
            name="data_augmentation",
        )
        base_model = EfficientNetB0(include_top=False, weights=None, input_shape=(224, 224, 3))
        base_model.trainable = False
        
        model = models.Sequential([
            img_augmentation, base_model, layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'), layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        model.build((None, 224, 224, 3))
        model.load_weights(model_filename)
        return model
    except Exception as e:
        return None

def import_and_predict(image_data, model):
    size = (224, 224)
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    img = np.asarray(image)
    if len(img.shape) == 2: img = np.stack((img,)*3, axis=-1)
    elif img.shape[2] == 4: img = img[:, :, :3]
    img_reshape = np.expand_dims(img, axis=0)
    img_preprocessed = preprocess_input(img_reshape)
    prediction = model.predict(img_preprocessed)
    return prediction

model = load_reconstructed_model()

# ----------------------------------------------------------------------------------
# 3. STRUKTUR MENU UTAMA (TABS)
# ----------------------------------------------------------------------------------
# Membuat Tab Navigasi
tab_home, tab_analisis, tab_info, tab_tentang = st.tabs(["Home", "Analisis", "Info Medis", "Tentang"])

# ==========================================
# TAB 1: HOME
# ==========================================
with tab_home:
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("# Deteksi Glaukoma AI")
        st.markdown("### Lindungi Penglihatan Anda Sejak Dini")
        st.write("Sistem cerdas berbasis Artificial Intelligence untuk membantu skrining awal kesehatan retina mata Anda dengan cepat dan akurat.")
        st.markdown("<br>", unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div style="text-align: center; margin-top: 20px;">
            <span style='font-size: 160px; opacity: 0.8;'>👁️</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Features Cards
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        st.markdown("""
        <div class="feature-card">
            <h2 style="color: #00ADB5;">🤖</h2>
            <h4>Deep Learning</h4>
            <p style="color: #aaa; font-size: 14px;">Ditenagai oleh EfficientNetB0 untuk analisis citra medis tingkat lanjut.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_f2:
        st.markdown("""
        <div class="feature-card">
            <h2 style="color: #00ADB5;">⚡</h2>
            <h4>Real-time</h4>
            <p style="color: #aaa; font-size: 14px;">Dapatkan hasil prediksi hanya dalam hitungan detik setelah upload.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_f3:
        st.markdown("""
        <div class="feature-card">
            <h2 style="color: #00ADB5;">🛡️</h2>
            <h4>Privasi Aman</h4>
            <p style="color: #aaa; font-size: 14px;">Data gambar diproses sementara dan tidak disimpan permanen.</p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# TAB 2: ANALISIS
# ==========================================
with tab_analisis:
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_center = st.columns([1, 2, 1])
    with col_center[1]:
        st.markdown("<h3 style='text-align: center;'>Upload Citra Fundus</h3>", unsafe_allow_html=True)
        
        if model is None:
            st.error("⚠️ Model gagal dimuat. Cek file .keras Anda.")
        
        # File Uploader
        file = st.file_uploader("", type=["jpg", "png", "jpeg"])

        if file is not None:
            image = Image.open(file)
            st.image(image, caption="Preview Gambar", use_column_width=True)
            
            if st.button("🔍 Jalankan Analisis", use_container_width=True):
                with st.spinner('Sedang menganalisis struktur retina...'):
                    prediction_val = import_and_predict(image, model)
                    score = prediction_val[0][0]
                    
                    # Logic
                    if score > 0.5:
                        label = "NORMAL"
                        confidence = score * 100
                        color_res = "#00ADB5" # Cyan
                        msg = "Struktur mata terlihat sehat dan normal."
                    else:
                        label = "GLAUKOMA"
                        confidence = (1 - score) * 100
                        color_res = "#FF4B4B" # Merah Terang
                        msg = "Terdeteksi pola yang mengindikasikan Glaukoma."

                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Result Card
                    st.markdown(f"""
                    <div style="background-color: #1E1E1E; padding: 30px; border-radius: 15px; border: 2px solid {color_res}; text-align: center;">
                        <h4 style="color: #aaa; margin: 0;">Hasil Prediksi</h4>
                        <h1 style="color: {color_res}; font-size: 48px; margin: 10px 0;">{label}</h1>
                        <p style="color: #fff; font-size: 18px;">Tingkat Keyakinan: <b>{confidence:.2f}%</b></p>
                        <hr style="border-color: #333;">
                        <p style="color: #ccc;">{msg}</p>
                    </div>
                    """, unsafe_allow_html=True)

# ==========================================
# TAB 3: INFO MEDIS
# ==========================================
with tab_info:
    col_info1, col_info2 = st.columns([2, 1])
    
    with col_info1:
        st.markdown("### Apa itu Glaukoma?")
        st.markdown("""
        <div style="color: #ccc; line-height: 1.6;">
        Glaukoma adalah kerusakan pada saraf optik mata yang sering disebabkan oleh tekanan bola mata yang tinggi. 
        Saraf optik menghubungkan mata ke otak, sehingga kerusakan ini dapat menyebabkan kebutaan permanen jika tidak ditangani.
        <br><br>
        Sering disebut sebagai <i>"Pencuri Penglihatan dalam Diam"</i> karena seringkali tidak menunjukkan gejala pada tahap awal.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Faktor Risiko Utama")
        st.markdown("""
        <div class="warning-box">
        <ul style="margin-bottom: 0;">
            <li>Usia > 60 tahun</li>
            <li>Riwayat keluarga dengan glaukoma</li>
            <li>Penggunaan obat kortikosteroid jangka panjang</li>
            <li>Memiliki penyakit Diabetes atau Hipertensi</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_info2:
        st.markdown("### Gejala Umum")
        st.markdown("""
        <div class="feature-card" style="text-align: left;">
            <p>🔴 Penglihatan kabur</p>
            <p>🔴 Nyeri mata hebat</p>
            <p>🔴 Sakit kepala</p>
            <p>🔴 Mual & muntah</p>
            <p>🔴 Melihat pelangi di sekitar lampu</p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# TAB 4: TENTANG
# ==========================================
with tab_tentang:
    st.markdown("### Tentang Aplikasi")
    
    st.markdown("""
    <div style="background-color: #1E1E1E; padding: 25px; border-radius: 10px; margin-bottom: 20px;">
        <h4 style="color: #00ADB5;">Sistem Deteksi Dini</h4>
        <p style="color: #ccc;">
        Aplikasi ini dikembangkan sebagai alat bantu skrining awal (pre-screening) untuk mendeteksi kemungkinan Glaukoma melalui citra fundus retina.
        Menggunakan arsitektur <b>EfficientNetB0</b> yang telah dilatih dengan ribuan data citra medis.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="warning-box" style="border-left: 4px solid #FFD700;">
        <h4 style="color: #FFD700;">⚠️ Disclaimer Penting</h4>
        <p style="color: #ccc; margin-bottom: 0;">
        Hasil analisis dari aplikasi ini <b>BUKANLAH DIAGNOSIS MEDIS</b>. 
        Selalu konsultasikan hasil dengan Dokter Spesialis Mata (Ophthalmologist) untuk pemeriksaan lebih lanjut dan penanganan yang tepat.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; color: #555;'>© 2025 Glaucoma Detection System</div>", unsafe_allow_html=True)