import streamlit as st
import pickle
import re
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =========================================
# LOAD MODEL
# =========================================

model = load_model("model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Comment Toxicity Detection",
    layout="wide"
)

# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("Navigation")

option = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "Bulk Prediction",
        "Visualization"
    ]
)

# =========================================
# TEXT CLEANING
# =========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z]', ' ', text)

    return text

# =========================================
# HOME PAGE
# =========================================

if option == "Home":

    st.title("💬 Comment Toxicity Detection")

    st.write(
        "Detect whether a comment is Toxic or Non-Toxic using Deep Learning."
    )

    user_input = st.text_area(
        "Enter Your Comment"
    )

    if st.button("Predict"):

        cleaned = clean_text(user_input)

        seq = tokenizer.texts_to_sequences([cleaned])

        padded = pad_sequences(
            seq,
            maxlen=100
        )

        prediction = model.predict(padded)

        score = prediction[0][0]

        st.subheader(f"Toxicity Score: {score:.2f}")

        if score > 0.5:
            st.error("⚠ Toxic Comment Detected")
        else:
            st.success("✅ Non-Toxic Comment")

# =========================================
# BULK PREDICTION
# =========================================

elif option == "Bulk Prediction":

    st.title("📂 Bulk Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        if 'comment_text' in data.columns:

            predictions = []

            for text in data['comment_text']:

                cleaned = clean_text(str(text))

                seq = tokenizer.texts_to_sequences([cleaned])

                padded = pad_sequences(
                    seq,
                    maxlen=100
                )

                prediction = model.predict(padded)

                score = prediction[0][0]

                if score > 0.5:
                    predictions.append("Toxic")
                else:
                    predictions.append("Non-Toxic")

            data['Prediction'] = predictions

            st.write(data.head())

            csv = data.to_csv(index=False).encode('utf-8')

            st.download_button(
                "Download Predictions",
                csv,
                "predictions.csv",
                "text/csv"
            )

        else:
            st.error(
                "CSV must contain comment_text column"
            )

# =========================================
# VISUALIZATION
# =========================================

elif option == "Visualization":

    st.title("📊 Toxicity Visualizations")

    # Sample data
    toxic = 35
    non_toxic = 65

    # Pie chart
    fig, ax = plt.subplots()

    ax.pie(
        [toxic, non_toxic],
        labels=["Toxic", "Non-Toxic"],
        autopct='%1.1f%%'
    )

    st.pyplot(fig)

    # Word Cloud
    sample_text = """
    toxic hate abuse angry stupid idiot
    nice great wonderful happy learning
    """

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='black'
    ).generate(sample_text)

    fig2, ax2 = plt.subplots()

    ax2.imshow(wordcloud)

    ax2.axis("off")

    st.pyplot(fig2)