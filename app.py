import pickle
import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Spam Detection App", layout="wide")

# Load model
model = load_model("model/spam_model.keras")

# Load tokenizer
with open("model/tokenizer.pickle", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 20

st.title("📩 Spam Message Detection Dashboard")
st.write("This project classifies SMS messages as Spam or Ham using Deep Learning.")

# Tabs
tab1, tab2, tab3 = st.tabs(["📨 Single Message", "📊 Dataset Insights", "📈 Model Performance"])

# ------------------ TAB 1 ------------------
with tab1:
    st.subheader("Single Message Classification")

    user_input = st.text_area("Enter your message:")

    if st.button("Analyze"):
        if user_input.strip() == "":
            st.warning("Please enter a message.")
        else:
            seq = tokenizer.texts_to_sequences([user_input])
            padded = pad_sequences(seq, maxlen=max_len, padding="post")

            prob = float(model.predict(padded, verbose=0)[0][0])

            if prob >= 0.5:
                st.error(f"🚫 SPAM detected\n\nProbability: {prob:.2f}")
            else:
                st.success(f"✅ NOT SPAM\n\nProbability: {prob:.2f}")

# ------------------ TAB 2 ------------------
with tab2:
    st.subheader("Dataset Insights")

    df = pd.read_csv("data/spam.csv")

    st.write("Sample Data:")
    st.dataframe(df, use_container_width=True)

    st.write("Class Distribution:")
    st.bar_chart(df["label"].value_counts())

# ------------------ TAB 3 ------------------
with tab3:
    st.subheader("Model Performance")

    st.image("graphs/accuracy.png", caption="Accuracy Graph", use_container_width=True)
    st.image("graphs/loss.png", caption="Loss Graph", use_container_width=True)

    st.success("Model trained successfully with performance graphs.")