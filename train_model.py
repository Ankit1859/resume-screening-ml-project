
import pandas as pd
import re
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = text.lower()
    return text

df = pd.read_csv("dataset/resumes.csv")
df["clean_resume"] = df["Resume"].apply(clean_text)

tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(df["clean_resume"])
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf.pkl", "wb"))

print("Model trained and saved successfully!")
sample_resume = """
I have experience in Python, machine learning, pandas, numpy and data analysis.
"""

sample_clean = clean_text(sample_resume)
sample_vector = tfidf.transform([sample_clean])

prediction = model.predict(sample_vector)

print("Predicted Job Category:", prediction[0])