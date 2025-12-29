"""
PROJECT: AI TEXT SUMMARIZATION TOOL
INTERN: [YOUR NAME]
ID: [YOUR INTERN ID]
DOMAIN: NATURAL LANGUAGE PROCESSING
BATCH: [YOUR BATCH DETAILS]

DESCRIPTION: 
This script utilizes the Hugging Face Transformers library to perform 
abstractive text summarization. It uses the 'BART' model, which is 
specifically trained for summarizing lengthy articles into concise text.
"""

from transformers import pipeline

def run_summarization_tool():
    # 1. Initialize the NLP Pipeline
    # We use 'facebook/bart-large-cnn' because it is optimized for news-style summarization.
    print("Loading NLP Model... Please wait (this may take a moment on first run).")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    # 2. Input Section
    print("\n" + "="*50)
    print("      CODTECH NLP SUMMARIZATION TOOL      ")
    print("="*50)
    
    print("\nEnter the lengthy text/article you want to summarize:")
    user_input = input(">> ")

    # Basic validation to check if input is provided
    if len(user_input.split()) < 50:
        print("\n[SYSTEM NOTE]: Input is short. Summarization works best on longer texts.")

    # 3. Processing Section
    print("\nProcessing your summary...")
    
    # max_length: The maximum length of the summary
    # min_length: The minimum length of the summary
    # do_sample: Set to False for deterministic, consistent output
    summary_output = summarizer(
        user_input, 
        max_length=150, 
        min_length=40, 
        do_sample=False
    )

    # 4. Output Section
    print("\n" + "-"*20 + " CONCISE SUMMARY " + "-"*20)
    print(summary_output[0]['summary_text'])
    print("-" * 57)

if __name__ == "__main__":
    try:
        run_summarization_tool()
    except KeyboardInterrupt:
        print("\nTool closed by user.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")