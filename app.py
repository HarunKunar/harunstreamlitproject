import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(page_title="Wine Dataset App", layout="wide")
st.title("🍷 Wine Dataset Analizi")

columns = [
    "target", "alcohol", "malic_acid", "ash", "alcalinity_of_ash",
    "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols",
    "proanthocyanins", "color_intensity", "hue",
    "od280/od315_of_diluted_wines", "proline"
]

df = pd.read_csv("wine.data", header=None, names=columns)

st.subheader("📊 Veri Önizleme")
st.dataframe(df.head())

st.subheader("📈 Alcohol Dağılımı")
fig, ax = plt.subplots()
ax.hist(df["alcohol"], bins=20)
st.pyplot(fig)

st.subheader("🔬 PCA Analizi")

X = df.drop(columns=["target"])
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

fig2, ax2 = plt.subplots()
ax2.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.7)
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")

st.pyplot(fig2)
