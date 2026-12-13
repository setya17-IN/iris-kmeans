import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import KMeans

FITUR = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

st.set_page_config(page_title="K-Means Iris", page_icon="🌸", layout="wide")


@st.cache_resource
def muat_model():
    """Memuat model yang sudah dilatih (tanpa training ulang)."""
    paket = joblib.load("kmeans_model.joblib")
    df = pd.read_csv("iris_berlabel.csv")
    scaler, km = paket["scaler"], paket["kmeans"]
    X = scaler.transform(df[FITUR].values)
    return df, scaler, km, X


@st.cache_data
def hitung_elbow(_X, k_max=9):
    """Inertia untuk k = 1..k_max (sama seperti bagian Elbow di notebook)."""
    ks = list(range(1, k_max + 1))
    inertias = [
        KMeans(n_clusters=k, random_state=42, n_init=10).fit(_X).inertia_
        for k in ks
    ]
    return ks, inertias


df, scaler, km, X = muat_model()

st.title("🌸 Clustering Iris dengan K-Means")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Data", "Hasil Clustering", "Mencari K (Elbow)", "Prediksi Data Baru"]
)

# ---------------- TAB 1: DATA ----------------
with tab1:
    st.subheader("Dataset Iris")
    st.write(f"Jumlah data: **{len(df)}** baris")
    st.dataframe(df, use_container_width=True)
    st.subheader("Statistik Deskriptif")
    st.dataframe(df[FITUR].describe().round(2), use_container_width=True)

# ---------------- TAB 2: HASIL CLUSTERING ----------------
with tab2:
    st.subheader("Visualisasi Hasil Clustering")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, (i, j, nama) in zip(ax, [(0, 1, "Sepal"), (2, 3, "Petal")]):
        a.scatter(X[:, i], X[:, j], c=km.labels_, alpha=0.6)
        a.scatter(km.cluster_centers_[:, i], km.cluster_centers_[:, j],
                  marker="*", s=250, c="red", label="Centroid")
        a.set_xlabel(FITUR[i])
        a.set_ylabel(FITUR[j])
        a.set_title(f"Hasil Clustering K-Means ({nama})")
        a.legend()
    st.pyplot(fig)

    st.subheader("Jumlah Data per Cluster")
    st.dataframe(
        df["Cluster"].value_counts().sort_index().rename("Jumlah data"),
        use_container_width=True,
    )
    st.subheader("Rata-rata Fitur per Cluster")
    st.dataframe(df.groupby("Cluster")[FITUR].mean().round(2),
                 use_container_width=True)
    st.subheader("Dataset dengan Label Cluster")
    st.dataframe(df, use_container_width=True)

# ---------------- TAB 3: ELBOW ----------------
with tab3:
    st.subheader("Mencari Nilai K Terbaik (Elbow Method)")
    ks, inertias = hitung_elbow(X)
    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    ax2.plot(ks, inertias, marker="o")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Sum of error (inertia)")
    ax2.set_xticks(ks)
    st.pyplot(fig2)
    st.dataframe(
        pd.DataFrame({"k": ks, "Inertia": [round(v, 3) for v in inertias]}),
        use_container_width=True, hide_index=True,
    )
    st.info("Siku (elbow) terbentuk di **K = 3**, sehingga jumlah cluster "
            "yang dipakai adalah 3.")

# ---------------- TAB 4: PREDIKSI ----------------
with tab4:
    st.subheader("Prediksi Data Baru")
    st.write("Masukkan ukuran bunga, lalu lihat masuk ke cluster mana.")
    kolom = st.columns(4)
    nilai = {}
    for kol, f in zip(kolom, FITUR):
        nilai[f] = kol.slider(f, float(df[f].min()), float(df[f].max()),
                              float(df[f].mean()), 0.1)

    data_baru = pd.DataFrame([nilai])[FITUR]
    titik = scaler.transform(data_baru.values)
    cluster = int(km.predict(titik)[0])
    st.success(f"Data tersebut masuk ke **Cluster {cluster}**")
    st.dataframe(data_baru, use_container_width=True)

    fig3, ax3 = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, (i, j, nama) in zip(ax3, [(0, 1, "Sepal"), (2, 3, "Petal")]):
        a.scatter(X[:, i], X[:, j], c=km.labels_, alpha=0.6)
        a.scatter(km.cluster_centers_[:, i], km.cluster_centers_[:, j],
                  marker="*", s=250, c="red", label="Centroid")
        a.scatter(titik[0, i], titik[0, j], marker="X", s=200,
                  c="black", label="Data baru")
        a.set_xlabel(FITUR[i])
        a.set_ylabel(FITUR[j])
        a.set_title(nama)
        a.legend()
    st.pyplot(fig3)
