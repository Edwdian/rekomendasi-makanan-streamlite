import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("food_nutrisi.csv")

st.title("🍽️ Sistem Rekomendasi Makanan Berdasarkan Kandungan Nutrisi (K-Means Clustering)")
st.write("Dataset awal:")
st.dataframe(df.head())


# =========================
# 2. PILIH FITUR NUMERIK
# =========================
numeric_cols = ["calories", "protein", "carbs", "fat", "iron", "vitamin_c"]
data_numeric = df[numeric_cols]

# =========================
# 🔥 FIX: HANDLE MISSING VALUE (menghindari error NaN)
# =========================
imputer = SimpleImputer(strategy="mean")
data_imputed = imputer.fit_transform(data_numeric)

# Normalisasi
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_imputed)


# =========================
# 3. TENTUKAN JUMLAH CLUSTER (ELBOW METHOD)
# =========================
st.subheader("📌 Menentukan Jumlah Cluster (Elbow Method)")

inertia = []
K = range(2, 11)

for k in K:
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(data_scaled)
    inertia.append(model.inertia_)

fig, ax = plt.subplots()
ax.plot(K, inertia, marker='o')
ax.set_title("Elbow Method")
ax.set_xlabel("Jumlah Cluster")
ax.set_ylabel("Inertia (SSE)")
st.pyplot(fig)


# =========================
# 4. PILIH CLUSTER DARI USER
# =========================
st.subheader("🎯 Pilih Jumlah Cluster")
k_optimal = st.slider("Berapa cluster yang ingin digunakan?", 2, 10, value=4)

kmeans = KMeans(n_clusters=k_optimal, random_state=42)
df["cluster"] = kmeans.fit_predict(data_scaled)

st.success(f"Clustering selesai dengan {k_optimal} cluster!")
st.write(df.head())


# =========================
# 5. VISUALISASI PCA 2D
# =========================
st.subheader("📊 Visualisasi Cluster (PCA 2D)")

pca = PCA(n_components=2)
pca_result = pca.fit_transform(data_scaled)

df["PCA1"] = pca_result[:, 0]
df["PCA2"] = pca_result[:, 1]

fig2, ax2 = plt.subplots()
scatter = ax2.scatter(df["PCA1"], df["PCA2"], c=df["cluster"], cmap='viridis')
plt.colorbar(scatter)
ax2.set_title("Visualisasi Makanan Berdasarkan Cluster (PCA)")
ax2.set_xlabel("PCA1")
ax2.set_ylabel("PCA2")
st.pyplot(fig2)


# =========================
# 6. FITUR REKOMENDASI MAKANAN
# =========================
st.subheader("🍏 Rekomendasi Makanan Serupa")

selected_food = st.selectbox("Pilih makanan:", df["food_name"].values)

def recommend_food(food_name, df, top_n=5):
    cluster_label = df[df["food_name"] == food_name]["cluster"].values[0]
    result = df[df["cluster"] == cluster_label].head(top_n)
    return result[["food_name", "category", "calories", "protein", "carbs", "fat", "vitamin_c"]]

st.write(f"Rekomendasi makanan serupa dengan **{selected_food}**:")
st.dataframe(recommend_food(selected_food, df))


# =========================
# 7. SIMPAN HASIL
# =========================
if st.button("💾 Simpan Hasil Clustering"):
    df.to_csv("food_clustered.csv", index=False)
    st.success("File berhasil disimpan sebagai food_clustered.csv")
