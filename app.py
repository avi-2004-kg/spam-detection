import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (if not downloaded)
nltk.download('stopwords')

# Load the trained model and vectorizer
with open("spam_classifier.pkl", "rb") as model_file:
    classifier = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

# --- Unified Preprocessing Function (same as training) ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# Streamlit App UI
st.title("📧 Spam Email Detection App")
st.write("Enter an email message to check if it's **Spam (1) or Ham (0)**.")

# User Input
email_text = st.text_area("Enter email content here...")

if st.button("Check Email"):
    if email_text.strip():  # Ensure input is not empty
        email_processed = preprocess_text(email_text)
        email_tfidf = vectorizer.transform([email_processed])
        prediction = classifier.predict(email_tfidf)[0]  # Get prediction as an integer
        
        # Display the prediction result
        if prediction == 1:
            st.error("🚨 **This email is Spam!** (Prediction: `1`)")
        else:
            st.success("✅ **This email is Ham (Not Spam)!** (Prediction: `0`)")

        # Debugging Information
        st.markdown("#### 🔍 Debugging Information:")
        st.write(f"**Processed Email:** `{email_processed}`")
        st.write(f"**Vectorized Input Shape:** {email_tfidf.shape}")
    else:
        st.warning("⚠️ Please enter some text before checking.")

# Footer
st.markdown("---")
st.markdown("🔍 Built with **Streamlit & Machine Learning** | 👨‍💻 Developed by You")
