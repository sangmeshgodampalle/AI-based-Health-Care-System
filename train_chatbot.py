import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import joblib
import random

# Load the dataset
with open("faq_dataset.json", "r") as f:
    data = json.load(f)

questions = []
answers = []

# Flatten the JSON: link each pattern to a response
for entry in data:
    for pattern in entry["patterns"]:
        questions.append(pattern)
        answers.append(random.choice(entry["responses"]))  # Use one response per question

# Create DataFrame
df = pd.DataFrame({"question": questions, "answer": answers})

# Build model pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train and save
pipeline.fit(df["question"], df["answer"])
joblib.dump(pipeline, "chatbot_model.pkl")
print("Chatbot model trained and saved.")
