
import streamlit as st
import torch
from PIL import Image, ImageDraw
from huggingface_hub import hf_hub_download

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide"
)

REPO_ID = "arini-0110/deteksi-penyakit-daun-tomat"
MODEL_FILENAME = "best_model.pth"

device = torch.device("cpu")


# ==========================================
# 2. MEMUAT MODEL DARI HUGGING FACE
# ==========================================

@st.cache_resource
def load_model():

    # Download model dari Hugging Face
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    # Membaca checkpoint
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    num_classes = len(class_names) + 1

    # Membuat arsitektur Faster R-CNN
    model = fasterrcnn_resnet50_fpn(
        weights=None
    )

    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    # Memuat bobot hasil training
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, class_names


# ==========================================
# 3. FUNGSI DETEKSI PENYAKIT
# ==========================================

def deteksi_penyakit(image, threshold):

    image = image.convert("RGB")

    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    hasil_gambar = image.copy()
    draw = ImageDraw.Draw(hasil_gambar)

    daftar_hasil = []

    for box, label, score in zip(
        boxes, labels, scores
    ):

        confidence = score.item()

        if confidence < threshold:
            continue

        label_id = label.item()

        if label_id < 1 or label_id > len(class_names):
            continue

        nama_penyakit = class_names[label_id - 1]

        x1, y1, x2, y2 = box.tolist()

        # Membuat bounding box
        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4
        )

        teks = (
            f"{nama_penyakit} "
            f"({confidence * 100:.2f}%)"
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            teks,
            fill="red"
        )

        daftar_hasil.append({
            "penyakit": nama_penyakit,
            "confidence": confidence * 100
        })

    return hasil_gambar, daftar_hasil


# ==========================================
# 4. TAMPILAN UTAMA WEBSITE
# ==========================================

st.title("🍅 Deteksi Penyakit Daun Tomat")

st.write(
    "Aplikasi ini menggunakan metode Faster R-CNN "
    "ResNet50 FPN untuk mendeteksi penyakit pada "
    "daun tomat berdasarkan gambar yang diunggah."
)

st.divider()

# Memuat model
try:
    with st.spinner("Memuat model deteksi..."):
        model, class_names = load_model()

    st.success("Model berhasil dimuat!")

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# ==========================================
# 5. UPLOAD GAMBAR
# ==========================================

st.subheader("Upload Gambar Daun Tomat")

uploaded_file = st.file_uploader(
    "Pilih gambar daun tomat",
    type=["jpg", "jpeg", "png"]
)

threshold = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)


# ==========================================
# 6. PROSES DETEKSI
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asli")
        st.image(
            image,
            use_container_width=True
        )

    if st.button(
        "🔍 Deteksi Penyakit",
        type="primary"
    ):

        with st.spinner("Sedang melakukan deteksi..."):

            hasil_gambar, daftar_hasil = deteksi_penyakit(
                image,
                threshold
            )

        with col2:
            st.subheader("Hasil Deteksi")
            st.image(
                hasil_gambar,
                use_container_width=True
            )

        st.divider()
        st.subheader("Hasil Identifikasi")

        if daftar_hasil:

            st.success(
                f"Berhasil mendeteksi {len(daftar_hasil)} objek."
            )

            for i, hasil in enumerate(daftar_hasil, start=1):

                st.write(
                    f"**{i}. {hasil['penyakit']}**"
                )

                st.write(
                    f"Confidence: "
                    f"{hasil['confidence']:.2f}%"
                )

        else:

            st.warning(
                "Tidak ditemukan objek dengan confidence "
                "di atas threshold yang ditentukan."
            )


# ==========================================
# 7. INFORMASI MODEL
# ==========================================

st.divider()

st.subheader("Informasi Model")

st.write("**Metode:** Faster R-CNN ResNet50 FPN")
st.write("**Dataset:** Tomato Leaf Diseases")
st.write("**Jumlah Kategori:** 10 kelas")
st.write("**Bobot Model:** Best Model hasil training")
st.write("**Pemrosesan:** CPU")

st.caption(
    "UAS Citra Digital - Deteksi Penyakit Daun Tomat"
)
