
import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

# ==================================
# KONFIGURASI APLIKASI
# ==================================

st.set_page_config(
    page_title="Deteksi Penyakit Daun Tomat",
    page_icon="🍅",
    layout="wide"
)

MODEL_PATH = "best_model.pth"

device = torch.device("cpu")


# ==================================
# MEMUAT MODEL
# ==================================

@st.cache_resource
def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    num_classes = len(class_names) + 1

    model = fasterrcnn_resnet50_fpn(weights=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model, class_names


# ==================================
# FUNGSI DETEKSI
# ==================================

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

    for box, label, score in zip(boxes, labels, scores):

        confidence = score.item()

        if confidence < threshold:
            continue

        label_id = label.item()

        if label_id < 1 or label_id > len(class_names):
            continue

        nama_penyakit = class_names[label_id - 1]

        x1, y1, x2, y2 = box.tolist()

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=4
        )

        teks = f"{nama_penyakit} ({confidence * 100:.2f}%)"

        draw.text(
            (x1, max(0, y1 - 20)),
            teks,
            fill="red"
        )

        daftar_hasil.append(
            f"- {nama_penyakit} | Confidence: {confidence * 100:.2f}%"
        )

    return hasil_gambar, daftar_hasil


# ==================================
# TAMPILAN WEBSITE
# ==================================

st.title("🍅 Deteksi Penyakit Daun Tomat")

st.write(
    "Aplikasi ini digunakan untuk mendeteksi penyakit "
    "pada daun tomat menggunakan metode Faster R-CNN ResNet50."
)

st.info(
    "Silakan unggah gambar daun tomat untuk melakukan proses deteksi."
)

# Memuat model
try:
    model, class_names = load_model()

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()


# Upload gambar
uploaded_file = st.file_uploader(
    "Upload gambar daun tomat",
    type=["jpg", "jpeg", "png"]
)

threshold = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)


# Proses deteksi
if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Gambar yang Diunggah")
    st.image(image, use_container_width=True)

    if st.button("Deteksi Penyakit", type="primary"):

        with st.spinner("Sedang mendeteksi penyakit..."):

            hasil_gambar, daftar_hasil = deteksi_penyakit(
                image,
                threshold
            )

        st.subheader("Hasil Deteksi")

        st.image(
            hasil_gambar,
            caption="Hasil Deteksi dengan Bounding Box",
            use_container_width=True
        )

        if daftar_hasil:

            st.success("Deteksi berhasil dilakukan!")

            for hasil in daftar_hasil:
                st.write(hasil)

        else:

            st.warning(
                "Tidak ditemukan objek dengan confidence "
                "di atas nilai threshold."
            )


# ==================================
# INFORMASI MODEL
# ==================================

st.divider()

st.subheader("Informasi Model")

st.write("**Metode:** Faster R-CNN ResNet50 FPN")
st.write("**Dataset:** Tomato Leaf Diseases")
st.write("**Jumlah Kelas:** 10 kategori")
st.write("**Model:** Best Model hasil training")

st.caption(
    "Aplikasi UAS Citra Digital - Deteksi Penyakit Daun Tomat"
)
