import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import time
import os
from datetime import datetime
from generate_icon import create_app_icon

# Ensure app icon is generated
create_app_icon()

# ==================================
# PAGE CONFIG
# ==================================
st.set_page_config(
    page_title="Deteksi Kerusakan Kemasan",
    page_icon="icon.png",
    layout="wide"
)

# ==================================
# CSS
# ==================================
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    text-align: center;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin-bottom: 4px;
    color: var(--text-color);
}

.sub-title {
    text-align: center;
    font-size: 15px;
    color: #64748B;
    margin-bottom: 30px;
    font-weight: 400;
}

/* Custom card style */
.custom-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.1);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05), 0 1px 2px rgba(0,0,0,0.025);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.custom-card:hover {
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.025);
}

.card-title {
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 16px;
    color: var(--text-color);
    display: flex;
    align-items: center;
    gap: 10px;
}

.sidebar-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--text-color);
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
}

/* Clean sidebar list */
.sidebar-list-item {
    font-size: 14px;
    margin-bottom: 6px;
    color: var(--text-color);
    display: flex;
    justify-content: space-between;
}

.sidebar-list-item span:first-child {
    color: #64748B;
    font-weight: 500;
}

.sidebar-list-item span:last-child {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ==================================
# LOAD MODEL
# ==================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model_kemasan.h5")

model = load_model()

# ==================================
# HEADER
# ==================================
st.markdown(
    '<div class="main-title"><i class="fa-solid fa-box-open" style="color:#3B82F6; margin-right:12px;"></i>Sistem Deteksi Kerusakan Kemasan</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Computer Vision Berbasis Deep Learning (MobileNetV2)</div>',
    unsafe_allow_html=True
)

# ==================================
# SIDEBAR
# ==================================
with st.sidebar:
    st.markdown('<div class="sidebar-title"><i class="fa-solid fa-circle-info" style="color:#3B82F6;"></i> Informasi Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="custom-card" style="padding: 16px; margin-bottom: 16px;">
        <div class="sidebar-list-item"><span>Model</span><span>MobileNetV2</span></div>
        <div class="sidebar-list-item"><span>Epoch</span><span>10</span></div>
        <div class="sidebar-list-item"><span>Dataset</span><span>1365</span></div>
        <div class="sidebar-list-item"><span>Kelas</span><span>3 (OK, NG, Unknown)</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-title"><i class="fa-solid fa-chart-line" style="color:#10B981;"></i> Performa Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="custom-card" style="padding: 16px;">
        <div class="sidebar-list-item"><span>Accuracy</span><span>93%</span></div>
        <div class="sidebar-list-item"><span>Precision</span><span>94%</span></div>
        <div class="sidebar-list-item"><span>Recall</span><span>93%</span></div>
        <div class="sidebar-list-item"><span>F1-Score</span><span>93%</span></div>
    </div>
    """, unsafe_allow_html=True)

# ==================================
# PILIH INPUT
# ==================================
st.markdown("### <i class='fa-solid fa-camera' style='color:#3B82F6; margin-right:8px;'></i> Input Gambar", unsafe_allow_html=True)

opsi = st.radio(
    "Pilih Metode Input",
    ["Upload Gambar", "Webcam"],
    horizontal=True,
    label_visibility="collapsed"
)

img = None

# ==================================
# UPLOAD FILE
# ==================================
if opsi == "Upload Gambar":

    uploaded_file = st.file_uploader(
        "Upload Gambar",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        img = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

# ==================================
# WEBCAM
# ==================================
else:

    camera = st.camera_input("Ambil Foto")

    if camera is not None:

        file_bytes = np.asarray(
            bytearray(camera.read()),
            dtype=np.uint8
        )

        img = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

# ==================================
# PROSES
# ==================================
if img is not None:

    start_time = time.time()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            img,
            channels="BGR",
            caption="Gambar Input",
            use_container_width=True
        )

    with col2:

        st.markdown("### <i class='fa-solid fa-microchip' style='color:#3B82F6; margin-right:8px;'></i> Status Sistem", unsafe_allow_html=True)

        progress = st.progress(0)

        status = st.empty()

        # STEP 1
        status.info("Memuat gambar...")
        progress.progress(20)
        time.sleep(0.5)

        # STEP 2
        status.info("Resize gambar menjadi 224x224...")
        img_resized = cv2.resize(
            img,
            (224, 224)
        )

        progress.progress(40)
        time.sleep(0.5)

        # STEP 3
        status.info("Normalisasi nilai piksel...")
        img_normalized = img_resized / 255.0

        progress.progress(60)
        time.sleep(0.5)

        # STEP 4
        status.info("Menjalankan CNN MobileNetV2...")

        img_input = np.expand_dims(
            img_normalized,
            axis=0
        )

        prediction = model.predict(
            img_input,
            verbose=0
        )

        progress.progress(80)
        time.sleep(0.5)

        # STEP 5
        status.info("Menghitung hasil prediksi...")
        progress.progress(100)

        time.sleep(0.5)

        status.success("Proses analisis selesai")

    end_time = time.time()

    lama_proses = end_time - start_time

    # ==================================
    # HASIL
    # ==================================
    kelas = np.argmax(prediction)

    confidence = np.max(prediction)

    labels = ["NG", "OK", "Unknown"]

    hasil = labels[kelas]

    st.markdown("---")

    st.markdown("### <i class='fa-solid fa-square-poll-vertical' style='color:#3B82F6; margin-right:8px;'></i> Hasil Analisis", unsafe_allow_html=True)

    colA, colB, colC = st.columns(3)

    with colA:

        if hasil == "OK":

            st.success("OK - Kondisi Baik")

            st.write(
                "Kemasan terdeteksi dalam kondisi baik dan tidak ditemukan kerusakan visual."
            )

        elif hasil == "NG":

            st.error("NG - Terdeteksi Kerusakan")

            st.write(
                "Kemasan terdeteksi mengalami kerusakan berdasarkan pola yang dipelajari model."
            )

        else:

            st.warning("Unknown - Objek Tidak Dikenal")

            st.write(
                "Objek tidak termasuk kategori kemasan mie instan atau produk yang didukung."
            )

    with colB:

        st.metric(
            "Confidence",
            f"{confidence*100:.2f}%"
        )

    with colC:

        st.metric(
            "Waktu Proses",
            f"{lama_proses:.3f} detik"
        )

    st.markdown("---")

    # ==================================
    # PROBABILITAS
    # ==================================
    st.markdown("### <i class='fa-solid fa-chart-simple' style='color:#3B82F6; margin-right:8px;'></i> Probabilitas Kelas", unsafe_allow_html=True)

    ng = float(prediction[0][0])
    ok = float(prediction[0][1])
    unknow = float(prediction[0][2])

    st.write(f"NG : {ng*100:.2f}%")
    st.progress(ng)

    st.write(f"OK : {ok*100:.2f}%")
    st.progress(ok)

    st.write(f"Unknown : {unknow*100:.2f}%")
    st.progress(unknow)

    st.markdown("---")

    # ==================================
    # DETAIL
    # ==================================
    st.markdown("### <i class='fa-solid fa-table-list' style='color:#3B82F6; margin-right:8px;'></i> Rincian Hasil Klasifikasi", unsafe_allow_html=True)

    st.dataframe(
        {
            "Kelas": ["NG", "OK", "Unknown"],
            "Probabilitas (%)": [
                round(ng * 100, 2),
                round(ok * 100, 2),
                round(unknow * 100, 2)
            ]
        },
        use_container_width=True
    )

    # ==================================
    # LOG PROSES
    # ==================================
    st.markdown("### <i class='fa-solid fa-terminal' style='color:#64748B; margin-right:8px;'></i> Log Sistem", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background-color: var(--secondary-background-color); border: 1px solid rgba(128,128,128,0.1); border-radius: 8px; padding: 16px; font-family: monospace; font-size: 13px; line-height: 1.6;">
        <div style="color: #64748B; margin-bottom: 8px;">Waktu Analisis: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
        <div style="color: #10B981;">[SUCCESS] Memuat gambar selesai.</div>
        <div style="color: #10B981;">[SUCCESS] Preprocessing: Resize ke 224x224.</div>
        <div style="color: #10B981;">[SUCCESS] Preprocessing: Normalisasi piksel.</div>
        <div style="color: #10B981;">[SUCCESS] Model: Inference MobileNetV2 selesai.</div>
        <div style="color: #10B981;">[SUCCESS] Output: Hasil klasifikasi ditampilkan.</div>
    </div>
    """, unsafe_allow_html=True)