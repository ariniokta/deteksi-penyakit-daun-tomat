
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="TomatoCare | Deteksi Penyakit Daun Tomat",
    page_icon="🍃",
    layout="wide"
)


# ==========================================
# CSS TAMPILAN
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #f7faf7;
    }

    [data-testid="stSidebar"] {
        background-color: #edf4ed;
    }

    .main-title {
        color: #245c3a;
        font-size: 32px;
        font-weight: 650;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #68766b;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #245c3a;
        font-size: 22px;
        font-weight: 600;
        margin-top: 15px;
    }

    .info-box {
        background-color: white;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #e0e9e0;
        margin-bottom: 12px;
    }

    .footer {
        text-align: center;
        color: #78847a;
        font-size: 13px;
        padding: 25px 0 10px 0;
    }

    div.stButton > button {
        background-color: #34764b;
        color: white;
        border: none;
        border-radius: 7px;
        padding: 8px 22px;
    }

    div.stButton > button:hover {
        background-color: #245c3a;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# KONFIGURASI MODEL HUGGING FACE
# ==========================================

REPO_ID = "arini-0110/deteksi-penyakit-daun-tomat"
MODEL_FILENAME = "best_model.pth"


# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    class_names = checkpoint["class_names"]
    num_classes = len(class_names) + 1

    model = fasterrcnn_resnet50_fpn(
        weights=None
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, class_names


# ==========================================
# FUNGSI DETEKSI
# ==========================================

def deteksi_penyakit(image, threshold, model, class_names):

    image_tensor = F.to_tensor(image)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    result_image = image.copy()
    draw = ImageDraw.Draw(result_image)

    detected_objects = []

    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for box, label, score in zip(
        prediction["boxes"],
        prediction["labels"],
        prediction["scores"]
    ):

        confidence = float(score)

        if confidence < threshold:
            continue

        label_id = int(label)

        if label_id < 1 or label_id > len(class_names):
            continue

        class_name = class_names[label_id - 1]
        readable_name = class_name.replace("_", " ").title()

        x1, y1, x2, y2 = box.tolist()

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="#2d8a4b",
            width=4
        )

        label_text = f"{readable_name} ({confidence * 100:.1f}%)"

        text_box = draw.textbbox(
            (x1, y1),
            label_text,
            font=font
        )

        draw.rectangle(
            text_box,
            fill="#2d8a4b"
        )

        draw.text(
            (x1, y1),
            label_text,
            fill="white",
            font=font
        )

        detected_objects.append({
            "penyakit": readable_name,
            "confidence": confidence * 100
        })

    return result_image, detected_objects


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    "<h2 style='color:#245c3a;'>TomatoCare</h2>",
    unsafe_allow_html=True
)

st.sidebar.write("Sistem Deteksi Penyakit Daun Tomat")

menu = st.sidebar.radio(
    "Menu Navigasi",
    [
        "Beranda & Deteksi",
        "Informasi Model",
        "Tentang Aplikasi"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("TUGAS PROYEK UAS - Pengolahan Citra Digital")
st.sidebar.caption("ARINI OKTAVIANA RAMADHANI - 241011403014")



# ==========================================
# BERANDA DAN DETEKSI
# ==========================================

if menu == "Beranda & Deteksi":

    st.markdown(
        '<div class="main-title">Deteksi Penyakit Daun Tomat</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Identifikasi penyakit pada daun tomat menggunakan metode Deep Learning Faster R-CNN.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Unggah Gambar Daun Tomat</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah gambar daun tomat untuk mengetahui hasil deteksi penyakit."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Gambar yang Diunggah")

        st.image(
            image,
            caption="Gambar daun tomat",
            use_container_width=True
        )

        threshold = st.slider(
            "Tingkat Kepercayaan Deteksi",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Hasil deteksi di bawah nilai ini tidak akan ditampilkan."
        )

        if st.button("Mulai Deteksi", use_container_width=True):

            try:

                with st.spinner("Sedang memproses gambar..."):

                    model, class_names = load_model()

                    result_image, detected_objects = deteksi_penyakit(
                        image,
                        threshold,
                        model,
                        class_names
                    )

                st.markdown("---")

                st.markdown(
                    '<div class="section-title">Hasil Deteksi</div>',
                    unsafe_allow_html=True
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        image,
                        caption="Gambar Asli",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        result_image,
                        caption="Hasil Deteksi",
                        use_container_width=True
                    )

                if detected_objects:

                    st.success(
                        f"Ditemukan {len(detected_objects)} objek terdeteksi."
                    )

                    st.markdown("### Detail Hasil Deteksi")

                    for index, item in enumerate(detected_objects, 1):

                        st.write(
                            f"**{index}. {item['penyakit']}**"
                        )

                        st.progress(
                            min(int(item["confidence"]), 100)
                        )

                        st.caption(
                            f"Confidence: {item['confidence']:.2f}%"
                        )

                else:

                    st.info(
                        "Tidak ditemukan objek dengan tingkat kepercayaan sesuai batas yang dipilih."
                    )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat melakukan deteksi: {e}"
                )

    else:

        st.info(
            "Silakan unggah gambar daun tomat untuk memulai deteksi."
        )


# ==========================================
# INFORMASI MODEL
# ==========================================

elif menu == "Informasi Model":

    st.markdown(
        '<div class="main-title">Informasi Model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Informasi mengenai model Deep Learning yang digunakan dalam aplikasi.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Arsitektur Model")

    st.write("""
    Aplikasi ini menggunakan Faster R-CNN dengan backbone
    ResNet50 dan Feature Pyramid Network (FPN).

    Faster R-CNN digunakan untuk mendeteksi objek sekaligus
    menentukan lokasi objek pada gambar melalui bounding box.

    ResNet50 berfungsi sebagai ekstraktor fitur gambar,
    sedangkan FPN membantu model mengenali objek dengan
    ukuran yang berbeda-beda.
    """)

    st.markdown("---")

    st.markdown("### Dataset")

    st.write("""
    Dataset yang digunakan berasal dari Roboflow dengan
    format anotasi Pascal VOC. Model dikembangkan untuk
    mengenali 10 kategori penyakit dan kondisi daun tomat.
    """)

    class_names_display = [
        "Bacterial Spot",
        "Early Blight",
        "Healthy",
        "Late Blight",
        "Leaf Mold",
        "Mosaic Virus",
        "Septoria Spot",
        "Spotted Spider Mites",
        "Target Spot",
        "Yellow Leaf Curl"
    ]

    for index, name in enumerate(class_names_display, 1):
        st.write(f"{index}. {name}")

    st.markdown("---")

    st.markdown("### Konfigurasi Training")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Jumlah Epoch", "100")
        st.metric("Learning Rate", "0.005")

    with col2:
        st.metric("Batch Size", "2")
        st.metric("Optimizer", "SGD")

    st.write("Pretrained Weights: COCO")
    st.write("Momentum: 0.9")
    st.write("Weight Decay: 0.0005")

    st.markdown("---")

    st.markdown("### Hasil Evaluasi Model")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("mAP", "81.19%")

    with col2:
        st.metric("mAP50", "96.53%")

    with col3:
        st.metric("mAP75", "94.61%")

    st.caption(
        "Hasil tersebut merupakan evaluasi model pada dataset testing."
    )


# ==========================================
# TENTANG APLIKASI
# ==========================================

elif menu == "Tentang Aplikasi":

    st.markdown(
        '<div class="main-title">Tentang TomatoCare</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Informasi mengenai aplikasi dan pengembang.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Deskripsi Aplikasi")

    st.write("""
    TomatoCare merupakan aplikasi deteksi penyakit daun tomat
    berbasis Deep Learning yang dikembangkan untuk membantu
    mengenali penyakit pada daun tomat melalui gambar.

    Aplikasi ini menggunakan metode Faster R-CNN ResNet50 FPN
    yang telah dilatih menggunakan dataset penyakit daun tomat.
    Hasil deteksi ditampilkan dalam bentuk bounding box,
    nama kategori penyakit, dan confidence score.
    """)

    st.markdown("---")

    st.markdown("### Pengembang")

    st.write("**Nama:** Arini Oktaviana Ramadhani")
    st.write("**NIM:** 241011403014")
    st.write("**Kelas:** 05TPLP016")
    st.write("**Program Studi:** Teknik Informatika")
    st.write("**Universitas:** Universitas Pamulang")

    st.markdown("---")

    st.markdown("### Informasi Proyek")

    st.write("**Nama Aplikasi:** TomatoCare")
    st.write("**Mata Kuliah:** Pengolahan Citra Digital")
    st.write("**Metode:** Faster R-CNN ResNet50 FPN")
    st.write("**Bahasa Pemrograman:** Python")
    st.write("**Framework:** PyTorch dan Streamlit")


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    TomatoCare | Tugas Proyek UAS Pengolahan Citra Digital<br>
    Program Studi Teknik Informatika - Universitas Pamulang
</div>
""", unsafe_allow_html=True)
