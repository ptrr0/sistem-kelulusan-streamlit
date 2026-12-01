import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="Prediksi Kelulusan Mahasiswa", page_icon="🎓", layout="wide")

st.title("🎓 Sistem Prediksi Kelulusan Mahasiswa")
st.write(
    "Aplikasi pembelajaran AI untuk memperkirakan status kelulusan berdasarkan "
    "kehadiran, nilai tugas, UTS, dan UAS menggunakan algoritma Decision Tree."
)

st.info(
    "Dataset bawaan adalah DATA SINTETIS untuk demonstrasi, bukan data mahasiswa sungguhan. "
    "Untuk hasil proyek yang valid, ganti dengan data historis yang benar dan label kelulusan "
    "yang telah diverifikasi."
)

FEATURES = ["kehadiran", "nilai_tugas", "nilai_uts", "nilai_uas"]
TARGET = "status_kelulusan"

@st.cache_data
def load_default_data():
    return pd.read_csv("dataset_kelulusan_contoh.csv")

uploaded = st.sidebar.file_uploader("Unggah dataset CSV (opsional)", type=["csv"])
try:
    data = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
except Exception as e:
    st.error(f"Dataset gagal dibaca: {e}")
    st.stop()

st.sidebar.header("Pengaturan model")
max_depth = st.sidebar.slider("Kedalaman maksimum pohon", 1, 10, 4)
test_size = st.sidebar.slider("Proporsi data pengujian", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42)

missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
if missing:
    st.error("Kolom dataset belum sesuai. Kolom yang wajib ada: " + ", ".join(FEATURES + [TARGET]))
    st.stop()

data = data[FEATURES + [TARGET]].copy()
for c in FEATURES:
    data[c] = pd.to_numeric(data[c], errors="coerce")
data[TARGET] = data[TARGET].astype(str).str.strip()
data = data.dropna()

if len(data) < 10:
    st.error("Dataset terlalu sedikit atau banyak nilai kosong. Gunakan minimal 10 baris untuk demo; target tugas adalah minimal 100 baris.")
    st.stop()
if data[TARGET].nunique() < 2:
    st.error("Kolom status_kelulusan harus memiliki minimal dua kelas, misalnya Lulus dan Tidak Lulus.")
    st.stop()

st.subheader("1. Data yang digunakan")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah data valid", len(data))
c2.metric("Jumlah fitur", len(FEATURES))
c3.metric("Jumlah kelas", data[TARGET].nunique())
st.dataframe(data.head(20), use_container_width=True)

st.write("Distribusi status kelulusan")
st.bar_chart(data[TARGET].value_counts())

X = data[FEATURES]
y = data[TARGET]
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
    )
except ValueError:
    st.error("Pembagian data gagal. Pastikan setiap kelas memiliki cukup contoh data.")
    st.stop()

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=int(max_depth),
    random_state=int(random_state)
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

st.subheader("2. Hasil pelatihan dan pengujian")
m1, m2, m3 = st.columns(3)
m1.metric("Data latih", len(X_train))
m2.metric("Data uji", len(X_test))
m3.metric("Akurasi", f"{accuracy*100:.2f}%")

st.caption("Akurasi adalah proporsi prediksi yang benar pada data uji. Nilainya dapat berubah jika dataset atau pengaturan model berubah.")

st.write("Laporan klasifikasi")
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

st.write("Confusion matrix")
labels = list(model.classes_)
cm = confusion_matrix(y_test, pred, labels=labels)
cm_df = pd.DataFrame(cm, index=[f"Aktual: {x}" for x in labels], columns=[f"Prediksi: {x}" for x in labels])
st.dataframe(cm_df, use_container_width=True)

st.subheader("3. Fitur yang berpengaruh menurut model")
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
st.bar_chart(importance)

st.subheader("4. Pohon keputusan")
fig, ax = plt.subplots(figsize=(16, 8))
plot_tree(
    model, feature_names=FEATURES, class_names=[str(x) for x in model.classes_],
    filled=True, rounded=True, fontsize=8, ax=ax
)
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Coba prediksi data mahasiswa")
with st.form("form_prediksi"):
    col1, col2 = st.columns(2)
    with col1:
        hadir = st.slider("Kehadiran (%)", 0, 100, 85)
        tugas = st.slider("Nilai tugas", 0, 100, 80)
    with col2:
        uts = st.slider("Nilai UTS", 0, 100, 75)
        uas = st.slider("Nilai UAS", 0, 100, 78)
    submitted = st.form_submit_button("Prediksi kelulusan")

if submitted:
    sample = pd.DataFrame([{
        "kehadiran": hadir,
        "nilai_tugas": tugas,
        "nilai_uts": uts,
        "nilai_uas": uas
    }])
    result = model.predict(sample)[0]
    st.markdown(f"### Hasil prediksi: **{result}**")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)[0]
        prob_df = pd.DataFrame({"Status": model.classes_, "Probabilitas (%)": probabilities * 100})
        st.dataframe(prob_df.round(2), use_container_width=True)
    st.caption("Hasil ini merupakan prediksi model, bukan keputusan akademik resmi.")

st.subheader("6. Catatan penggunaan")
st.markdown(
    "- Format CSV wajib memiliki kolom `kehadiran`, `nilai_tugas`, `nilai_uts`, `nilai_uas`, dan `status_kelulusan`.\n"
    "- Kolom fitur harus berupa angka 0–100.\n"
    "- Label `status_kelulusan` harus berisi kategori, misalnya `Lulus` dan `Tidak Lulus`.\n"
    "- Jangan memasukkan nama, NIM, atau data pribadi jika tidak diperlukan.\n"
    "- Evaluasi model menggunakan data uji yang tidak dipakai saat pelatihan."
)
