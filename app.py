import streamlit as st
import re
from PyPDF2 import PdfReader
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# Optional: for heatmap visualization
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

# -------------------- PAGE SETUP --------------------
st.set_page_config(page_title="PDF Similarity Checker", layout="wide")
st.title("📚 PDF Similarity Checker")
st.write("Upload multiple PDF documents to compare their content similarity and detect possible plagiarism.")


# -------------------- HELPER FUNCTIONS --------------------
def extract_text_from_pdf(file):
    """Extract text from a PDF file using PyPDF2."""
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text.strip().replace('\n', ' ')


def clean_text(text):
    """Clean extracted text for better comparison."""
    text = re.sub(r'\s+', ' ', text)  # remove extra spaces/newlines
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text.lower())  # remove special chars
    return text


def get_remark(score):
    """Return a plagiarism remark based on similarity score."""
    if score > 0.8:
        return "🔴 High"
    elif score > 0.5:
        return "🟠 Moderate"
    else:
        return "🟢 Low"


def make_unique_names(names):
    """Ensure all filenames are unique to avoid duplicate DataFrame columns."""
    seen = {}
    unique_names = []
    for name in names:
        if name not in seen:
            seen[name] = 1
            unique_names.append(name)
        else:
            seen[name] += 1
            new_name = f"{name} ({seen[name]})"
            unique_names.append(new_name)
    return unique_names

if "clear_uploads" not in st.session_state:
    st.session_state.clear_uploads = False

# -------------------- FILE UPLOAD --------------------
uploaded_files = st.file_uploader("📁 Upload PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    st.write("**Uploaded files:**")
    for file in uploaded_files:
        st.write("-", file.name)

    # -------------------- TEXT EXTRACTION --------------------
    with st.spinner("Extracting and processing text..."):
        texts = []
        names = []
        for file in uploaded_files:
            raw_text = extract_text_from_pdf(file)
            cleaned = clean_text(raw_text)
            texts.append(cleaned)
            names.append(file.name)

        # Make names unique if duplicates exist
        names = make_unique_names(names)

    # -------------------- TF-IDF SIMILARITY --------------------
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    df_sim = pd.DataFrame(similarity_matrix, index=names, columns=names)

    # -------------------- DISPLAY RESULTS --------------------
    st.subheader("📊 Similarity Matrix (Cosine Similarity)")
    st.dataframe(df_sim.style.format("{:.2f}"))

    # -------------------- PLAGIARISM REMARKS --------------------
    remarks = df_sim.copy()
    for i in range(len(df_sim)):
        for j in range(len(df_sim)):
            if i != j:
                remarks.iloc[i, j] = get_remark(df_sim.iloc[i, j])
            else:
                remarks.iloc[i, j] = "—"

    st.subheader("📑 Plagiarism Remarks")
    st.dataframe(remarks)

    # -------------------- HEATMAP VISUALIZATION --------------------
    if SEABORN_AVAILABLE:
        st.subheader("🔥 Visual Similarity Heatmap")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df_sim, annot=True, cmap="YlGnBu", xticklabels=names, yticklabels=names)
        st.pyplot(fig)
    else:
        st.info("Install seaborn to see a heatmap visualization: `pip install seaborn`")

    # -------------------- CLEAR BUTTON --------------------
    # if st.button("🔄 Clear Files and Start Over"):
    #     st.session_state.clear_uploads = True
    #     st.rerun()
        # try:
        #     st.rerun()  # Streamlit 1.30+ (new)
        # except AttributeError:
        #     st.experimental_rerun()  # older versions

    if st.session_state.clear_uploads:
        uploaded_files = []  # effectively clear the uploaded files
        st.session_state.clear_uploads = False
    
    st.write("Prepared by Muhammad Aadil Yusuf (aadilyusuf99@gmail.com)")

else:
    st.info("👆 Please upload at least two PDF files to compare.")
