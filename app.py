import streamlit as st
import pickle
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

st.set_page_config(page_title="Topic Modelling Pendidikan (LDA)")

st.title("📚 Analisis Topik Pembelajaran Online")
st.write(
    "Aplikasi ini digunakan untuk menganalisis topik utama dari komentar atau pendapat siswa "
    "menggunakan metode **Latent Dirichlet Allocation (LDA)**."
)

# ======================
# Load model & vectorizer
# ======================
lda_model = pickle.load(open("lda_model.pkl", "rb"))
bow_vectorizer = pickle.load(open("bow_vectorizer.pkl", "rb"))

# ======================
# Preprocessing
# ======================
stemmer = PorterStemmer()
stop_words = set(stopwords.words('indonesian'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    tokens = [stemmer.stem(w) for w in tokens]
    return " ".join(tokens)

# ======================
# Input
# ======================
text_input = st.text_area(
    "Masukkan komentar atau pendapat terkait pembelajaran online:",
    placeholder="Contoh: Saya mengalami kendala internet saat pembelajaran daring..."
)

# ======================
# Proses Analisis
# ======================
if st.button("Analisis Topik"):
    if text_input.strip() == "":
        st.warning("Teks tidak boleh kosong")
    else:
        clean_text = preprocess_text(text_input)
        vec = bow_vectorizer.transform([clean_text])
        topic_dist = lda_model.transform(vec)

        # ======================
        # Tabel Distribusi Topik
        # ======================
        df_topic = pd.DataFrame(
            topic_dist,
            columns=[
                "Topik 1: Kendala Internet",
                "Topik 2: Interaksi dengan Guru",
                "Topik 3: Fleksibilitas Belajar",
                "Topik 4: Pemahaman Materi",
                "Topik 5: Kepuasan Belajar"
            ]
        )

        st.subheader("📊 Distribusi Topik")
        st.dataframe(df_topic)

        st.markdown(
            """
            **Keterangan Nilai:**
            - Nilai berada pada rentang **0 – 1**
            - Semakin besar nilainya, semakin dominan topik tersebut dalam teks
            - Topik dengan nilai tertinggi merupakan **topik utama**
            """
        )
