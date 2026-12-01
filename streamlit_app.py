import io
import pickle

import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Deploy Model", layout="centered")

@st.cache_resource
def muat_model_regresi():
    with open("model.pkl", "rb") as f:
        return pickle.load(f, encoding="bytes")

@st.cache_resource
def muat_model_ann():
    from tensorflow.keras.models import load_model
    return load_model("model.h5")

st.title("Deploy Model Machine Learning")
menu = st.sidebar.radio(
    "Pilih model",
    ["Regresi Linier: Biaya Asuransi", "ANN: Kucing vs Anjing"],
)

if menu.startswith("Regresi"):
    st.header("Prediksi Biaya Asuransi Anda")
    usia = st.number_input("Usia", min_value=0, max_value=120, value=20, step=1)
    kelamin = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
    perokok = st.selectbox("Perokok", ["Ya", "Tidak"])

    if st.button("Prediksi Sekarang"):
        model = muat_model_regresi()
        data = [int(usia)]
        data.extend([0, 1] if kelamin == "Laki-laki" else [1, 0])
        data.extend([0, 1] if perokok == "Ya" else [1, 0])
        hasil = round(float(model.predict([data])[0]), 2)
        st.success(f"Estimasi biaya asuransi Anda adalah USD {hasil}")
        st.write(f"Usia: {int(usia)} tahun")
        st.write(f"Jenis kelamin: {kelamin}")
        st.write(f"Status perokok: {perokok}")
else:
    st.header("Cat vs Dog")
    file = st.file_uploader(
        "Upload gambar kucing atau anjing", type=["jpg", "jpeg", "png"]
    )

    if file is not None:
        gambar = Image.open(io.BytesIO(file.getvalue())).convert("RGB")

        # preview dikecilkan dan dijadikan JPEG supaya pasti tampil
        preview = gambar.copy()
        preview.thumbnail((500, 500))
        st.image(preview, caption="Gambar yang di-upload", output_format="JPEG")

        model = muat_model_ann()
        kelas = {0: "Cat (Kucing)", 1: "Dog (Anjing)"}
        array = np.array(gambar.resize((256, 256), Image.NEAREST)) / 255.0
        array = np.expand_dims(array, 0)
        bit = int(np.round(model.predict(array)[0][0]))
        st.success(f"Hasil Prediksi: {kelas[bit]}")
