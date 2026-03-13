
import streamlit as st
import pickle
import re

model = pickle.load(open("model/model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = text.lower()
    return text

st.title("AI Resume Screening System")

resume = st.text_area("Paste Resume Text")

if st.button("Predict Category"):
    cleaned = clean_text(resume)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    st.success(f"Predicted Job Category: {prediction}")
