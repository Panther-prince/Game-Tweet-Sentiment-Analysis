import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Sentiment Analyzer Pro",
    page_icon="💭",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Dark Background with Animated Gradient */
    .stApp {
        background: linear-gradient(-45deg, #0f0c29, #302b63, #24243e, #0f0c29);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Main Container */
    .main .block-container {
        padding: 2rem 1rem;
        max-width: 900px;
    }
    
    /* Remove all default spacing */
    .element-container {
        margin: 0 !important;
        padding: 0 !important;
    }
    
    /* Custom Header */
    .header-container {
        text-align: center;
        margin-bottom: 3rem !important;
        padding: 2rem 0 !important;
        animation: fadeInDown 1s ease-out;
    }
    
    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff 0%, #00ffb3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(0, 212, 255, 0.3);
        letter-spacing: 2px;
    }
    
    .subtitle {
        color: #a0aec0;
        font-size: 1.1rem;
        font-weight: 300;
        letter-spacing: 1px;
        margin-top: 0.5rem;
    }
    
    @keyframes cardGlow {
        from { box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), 0 0 40px rgba(0, 212, 255, 0.1); }
        to { box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), 0 0 80px rgba(0, 212, 255, 0.2); }
    }
    
    /* Text Area Styling */
    .stTextArea label {
        color: #00d4ff !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        margin-bottom: 1rem !important;
        letter-spacing: 0.5px;
    }
    
    .stTextArea textarea {
        background: rgba(15, 15, 30, 0.6) !important;
        border: 2px solid rgba(0, 212, 255, 0.2) !important;
        border-radius: 16px !important;
        color: #e2e8f0 !important;
        padding: 1.2rem !important;
        font-size: 1rem !important;
        transition: all 0.4s ease !important;
        box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.3) !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #00d4ff !important;
        box-shadow: 
            0 0 20px rgba(0, 212, 255, 0.4),
            inset 0 2px 10px rgba(0, 0, 0, 0.3) !important;
        background: rgba(15, 15, 30, 0.8) !important;
    }
    
    .stTextArea textarea::placeholder {
        color: #718096 !important;
    }
    
    /* Button Styling */
    .stButton button {
        width: 100%;
        background: linear-gradient(135deg, #00d4ff 0%, #00ffb3 100%) !important;
        color: #0f0c29 !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 1rem 2rem !important;
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        letter-spacing: 1px;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.4) !important;
        margin-top: 1.5rem !important;
        text-transform: uppercase;
    }
    
    .stButton button:hover {
        transform: translateY(-4px) scale(1.02) !important;
        box-shadow: 0 10px 35px rgba(0, 212, 255, 0.6) !important;
    }
    
    .stButton button:active {
        transform: translateY(-2px) scale(1.01) !important;
    }
    
    /* Result Badge Styling */
    .result-badge {
        border-radius: 20px;
        padding: 2rem;
        margin-top: 2rem;
        text-align: center;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        animation: resultSlide 0.6s cubic-bezier(0.68, -0.55, 0.265, 1.55);
        border: 3px solid;
        position: relative;
        overflow: hidden;
    }
    
    @keyframes resultSlide {
        from {
            opacity: 0;
            transform: translateY(50px) scale(0.8);
        }
        to {
            opacity: 1;
            transform: translateY(0) scale(1);
        }
    }
    
    .positive-badge {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(5, 150, 105, 0.2) 100%);
        border-color: #10b981;
        color: #6ee7b7;
        box-shadow: 
            0 0 40px rgba(16, 185, 129, 0.4),
            inset 0 0 40px rgba(16, 185, 129, 0.1);
    }
    
    .negative-badge {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(220, 38, 38, 0.2) 100%);
        border-color: #ef4444;
        color: #fca5a5;
        box-shadow: 
            0 0 40px rgba(239, 68, 68, 0.4),
            inset 0 0 40px rgba(239, 68, 68, 0.1);
    }
    
    .neutral-badge {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2) 0%, rgba(37, 99, 235, 0.2) 100%);
        border-color: #3b82f6;
        color: #93c5fd;
        box-shadow: 
            0 0 40px rgba(59, 130, 246, 0.4),
            inset 0 0 40px rgba(59, 130, 246, 0.1);
    }
    
    .irrelevant-badge {
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.2) 0%, rgba(147, 51, 234, 0.2) 100%);
        border-color: #a855f7;
        color: #d8b4fe;
        box-shadow: 
            0 0 40px rgba(168, 85, 247, 0.4),
            inset 0 0 40px rgba(168, 85, 247, 0.1);
    }
    
    /* Hide default Streamlit messages */
    .stSuccess, .stError, .stInfo, .stWarning {
        display: none !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #718096;
        margin-top: 4rem !important;
        padding-top: 2rem !important;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        font-size: 0.9rem;
    }
    
    .footer a {
        color: #00d4ff;
        text-decoration: none;
        transition: color 0.3s ease;
    }
    
    .footer a:hover {
        color: #00ffb3;
    }
    
    /* Animations */
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Spinner Customization */
    .stSpinner > div {
        border-top-color: #00d4ff !important;
    }
    
    /* Hide ALL Streamlit default elements and spacing */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Remove default Streamlit spacing between elements */
    .block-container > div:first-child {
        padding-top: 0 !important;
    }
    
    /* Hide empty vertical blocks */
    [data-testid="stVerticalBlock"]:empty {
        display: none !important;
    }
    
    /* Remove gaps between custom sections */
    .element-container + .element-container {
        margin-top: 0 !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    with open("svm_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model()

# -------------------- NLP PREPROCESSING --------------------
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# -------------------- UI LAYOUT --------------------
# Header
st.markdown("""
<div class='header-container'>
    <div class='main-title'>💭 SENTIMENT ANALYZER</div>
    <div class='subtitle'>AI-Powered Emotion Detection • Real-Time Analysis</div>
</div>
""", unsafe_allow_html=True)

# Main Card - Opening
st.markdown("<div class='analysis-card'>", unsafe_allow_html=True)

# User Input
user_input = st.text_area(
    "📝 Enter Text to Analyze",
    height=160,
    placeholder="Type or paste your text here... (tweets, reviews, comments, messages)",
    help="The AI will analyze the emotional tone of your text",
    key="text_input"
)

# Analyze Button and Results
if st.button("⚡ Analyze Now"):
    if user_input.strip() == "":
        st.markdown("<div class='result-badge irrelevant-badge'>⚠️ Please Enter Text</div>", unsafe_allow_html=True)
    else:
        with st.spinner("🧠 Processing..."):
            cleaned = clean_text(user_input)
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]

            # Display Results
            if prediction == "Positive":
                st.markdown("<div class='result-badge positive-badge'>✨ Positive Sentiment</div>", unsafe_allow_html=True)
                st.balloons()
            elif prediction == "Negative":
                st.markdown("<div class='result-badge negative-badge'>⚡ Negative Sentiment</div>", unsafe_allow_html=True)
            elif prediction == "Neutral":
                st.markdown("<div class='result-badge neutral-badge'>🔷 Neutral Sentiment</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='result-badge irrelevant-badge'>🌀 Irrelevant Content</div>", unsafe_allow_html=True)

# Main Card - Closing
st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div class='footer'>
    <p>⚡ Powered by Advanced Machine Learning & Natural Language Processing</p>
    <p>Built with Streamlit • SVM Model • TF-IDF Vectorization</p>
</div>
""", unsafe_allow_html=True)
