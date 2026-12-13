import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

FITUR = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

st.set_page_config(page_title="K-Means Iris", page_icon="🌸")


@st.cache_resource
def muat_model():
    """Memuat model yang sudah dilatih (tanpa training ulang)."""
    paket = joblib.load("kmeans_model.joblib")
    df = pd.read_csv("iris_berlabel.csv")
    scaler, km = paket["scaler"], paket["kmeans"]
    X = scaler.transform(df[FITUR].values)
    return df, scaler, km, X


df, scaler, km, X = muat_model()

st.title("🌸 Clustering Iris dengan K-Means")
st.write("Masukkan ukuran bunga, lalu lihat masuk ke cluster mana.")

# ---- Input (sidebar) ----
st.sidebar.header("Input data baru")
nilai = {}
for f in FITUR:
    nilai[f] = st.sidebar.slider(
        f, float(df[f].min()), float(df[f].max()), float(df[f].mean()), 0.1
    )

# ---- Prediksi ----
data_baru = pd.DataFrame([nilai])[FITUR]
cluster = int(km.predict(scaler.transform(data_baru.values))[0])

st.subheader("Hasil Prediksi")
st.success(f"Data tersebut masuk ke **Cluster {cluster}**")
st.dataframe(data_baru)

# ---- Visualisasi ----
st.subheader("Visualisasi Cluster")
titik = scaler.transform(data_baru.values)
pasang = [(0, 1, "Sepal"), (2, 3, "Petal")]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (i, j, nama) in zip(ax, pasang):
    a.scatter(X[:, i], X[:, j], c=km.labels_, alpha=0.6)
    a.scatter(km.cluster_centers_[:, i], km.cluster_centers_[:, j],
              marker="*", s=250, c="red", label="Centroid")
    a.scatter(titik[0, i], titik[0, j], marker="X", s=200, c="black", label="Data baru")
    a.set_xlabel(FITUR[i]); a.set_ylabel(FITUR[j]); a.set_title(nama)
    a.legend()
st.pyplot(fig)

# ---- Ringkasan ----
st.subheader("Ringkasan per Cluster")
st.write(df["Cluster"].value_counts().sort_index().rename("Jumlah data"))
st.dataframe(df.groupby("Cluster")[FITUR].mean().round(2))

with st.expander("Lihat dataset + label cluster"):
    st.dataframe(df)
