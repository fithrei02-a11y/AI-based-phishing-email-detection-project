# ============================================
# PHISHING EMAIL PREDICTION
# Load model and predict new emails
# ============================================

import joblib
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (kalau belum)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ============================================
# STEP 1: LOAD MODEL & VECTORIZER
# ============================================
print("=" * 50)
print("📂 LOADING MODEL...")
print("=" * 50)

model = joblib.load('phishing_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

print("✅ Model loaded successfully!")
print("✅ Vectorizer loaded successfully!")

# ============================================
# STEP 2: TEXT CLEANING FUNCTION
# ============================================
def clean_text(text):
    """Clean email text - same as training"""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# ============================================
# STEP 3: PREDICTION FUNCTION
# ============================================
def predict_email(email_text):
    """Predict if email is phishing or legitimate"""
    # Clean the text
    cleaned = clean_text(email_text)
    
    # Transform using TF-IDF
    transformed = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(transformed)[0]
    probability = model.predict_proba(transformed)[0]
    
    # Result
    if prediction == 1:
        result = "PHISHING ❌"
        confidence = probability[1] * 100
    else:
        result = "LEGITIMATE ✅"
        confidence = probability[0] * 100
    
    return result, confidence, cleaned

# ============================================
# STEP 4: TEST WITH SAMPLE EMAILS
# ============================================
print("\n" + "=" * 50)
print("📧 TESTING WITH SAMPLE EMAILS")
print("=" * 50)

# Sample emails
test_emails = [
    # Phishing email
    "URGENT: Your PayPal account has been suspended. Please verify your identity immediately by clicking the link below. Failure to do so will result in permanent account closure.",
    
    # Legitimate email
    "Hi team, I've attached the report for this month. Please review and let me know if you have any questions. Thanks!",
    
    # Another phishing
    "Dear customer, we have detected suspicious activity on your bank account. Please login to confirm your details.",
    
    # Another legitimate
    "Meeting reminder: Project discussion at 3pm today. Please bring your laptop.",
]

for i, email in enumerate(test_emails, 1):
    print(f"\n--- Email {i} ---")
    print(f"Text: {email[:80]}...")
    result, confidence, cleaned = predict_email(email)
    print(f"Result: {result}")
    print(f"Confidence: {confidence:.2f}%")

# ============================================
# STEP 5: INTERACTIVE PREDICTION (TYPE YOUR OWN)
# ============================================
print("\n" + "=" * 50)
print("✏️ PREDICT YOUR OWN EMAIL")
print("=" * 50)
print("Type your email below (or type 'quit' to exit):")

while True:
    print("\n" + "-" * 40)
    user_input = input("📧 Enter email text: ")
    
    if user_input.lower() == 'quit':
        print("👋 Goodbye!")
        break
    
    if len(user_input.strip()) < 10:
        print("⚠️ Please enter at least 10 characters.")
        continue
    
    result, confidence, cleaned = predict_email(user_input)
    print(f"\n📊 Result: {result}")
    print(f"📊 Confidence: {confidence:.2f}%")
    print(f"📊 Cleaned text: {cleaned[:100]}...")