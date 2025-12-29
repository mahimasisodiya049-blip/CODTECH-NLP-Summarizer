"""
CODTECH IT SOLUTIONS INTERNSHIP TASK
Task: Text Summarization Tool with UI
Intern: [Your Name]
Domain: Natural Language Processing (NLP)
"""

import streamlit as st
from transformers import pipeline

# --- PAGE SETTINGS ---
st.set_page_config(page_title="CodTech AI Summarizer", page_icon="📝")

# --- MODEL LOADING (Optimized with Caching) ---
@st.cache_resource
def load_model():
    # Loading the BART model which is state-of-the-art for abstractive summarization
    return pipeline("summarization", model="facebook/bart-large-cnn")

# Initialize the model
summarizer = load_model()

# --- USER INTERFACE DESIGN ---
st.title("📝 NLP Text Summarizer")
st.markdown("Developed as part of the **CodTech IT Solutions** Internship.")
st.write("This tool uses Natural Language Processing to create concise summaries of long articles.")

# Sidebar for controls
st.sidebar.header("Tool Settings")
max_len = st.sidebar.slider("Maximum Summary Length", 50, 500, 150)
min_len = st.sidebar.slider("Minimum Summary Length", 10, 100, 45)

# Main input area
input_text = st.text_area("Paste your lengthy article here:", height=300)

# Execution Button
if st.button("Summarize Text"):
    if input_text.strip():
        with st.spinner("Analyzing text and generating summary..."):
            try:
                # NLP Processing
                summary = summarizer(
                    input_text, 
                    max_length=max_len, 
                    min_length=min_len, 
                    do_sample=False
                )
                
                # Output Results
                st.subheader("Final Summary")
                st.success(summary[0]['summary_text'])
                
                # Bonus: Character count comparison
                st.info(f"Original length: {len(input_text)} chars | Summary length: {len(summary[0]['summary_text'])} chars")
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter some text to summarize.")

# --- FOOTER ---
st.markdown("---")
st.caption("Internship Deliverable - Task 1: Text Summarization Tool")