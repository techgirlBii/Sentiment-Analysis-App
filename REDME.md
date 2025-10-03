📝 Sentiment Analysis Application

A web-based NLP application that performs sentiment analysis on product reviews.
Built with Flask (backend), Hugging Face Transformers (model), and HTML/CSS (frontend).

Users can paste product reviews into the app and instantly see whether the sentiment is Positive or Negative, along with a confidence score.

🚀 Features

✔️ Paste any product review and analyze instantly
✔️ Pre-trained transformer (DistilBERT-SST2) for accurate predictions
✔️ Web UI built with Flask + HTML/CSS
✔️ REST API (/api/sentiment) for programmatic use
✔️ Lightweight & easy to run locally

How to use:
Install dependencies:
pip install -r requirements.txt

Run the app:
python app.py