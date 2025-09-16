import pandas as pd
import re
import nltk
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords (still needed for nltk, even if we don't use them)
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Rename columns if necessary
data = data[['sms', 'label']]
data.columns = ['sms', 'label']

# Convert labels (ham = 0, spam = 1)
data['label'] = data['label'].astype(int)

# --- Preprocessing function (no stopword removal) ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)       # Remove special characters
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text

# Apply preprocessing
data['sms'] = data['sms'].apply(preprocess_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['sms'], data['label'], test_size=0.2, random_state=42
)

# TF-IDF with n-grams (1,2)
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Logistic Regression classifier
classifier = LogisticRegression(max_iter=1000)
classifier.fit(X_train_tfidf, y_train)

# Evaluate the model
accuracy = accuracy_score(y_test, classifier.predict(X_test_tfidf))
print(f"Model Accuracy: {accuracy:.2f}")
print("Classification Report:\n", classification_report(y_test, classifier.predict(X_test_tfidf)))

# Save the model and vectorizer
with open("spam_classifier.pkl", "wb") as model_file:
    pickle.dump(classifier, model_file)

with open("vectorizer.pkl", "wb") as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("✅ Model and vectorizer saved successfully!")
