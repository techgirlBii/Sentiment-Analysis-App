from flask import Flask, render_template, request, jsonify
from transformers import pipeline
import threading

app = Flask(__name__)

# Load pipeline lazily and thread-safe (first request may take some time while model downloads)
_sentiment_pipeline = None
_pipeline_lock = threading.Lock()

def get_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        with _pipeline_lock:
            if _sentiment_pipeline is None:
                # DistilBERT-based sentiment pipeline (fast & small)
                _sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    return _sentiment_pipeline

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    error = None
    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter a review text."
        else:
            try:
                classifier = get_pipeline()
                res = classifier(review[:1000])  # limit length to 1000 chars for speed
                # res is list of dicts: [{'label':'POSITIVE','score':0.999}]
                sentiment = res[0]
            except Exception as e:
                error = f"Error running model: {e}"
    return render_template("index.html", sentiment=sentiment, error=error)

@app.route("/api/sentiment", methods=["POST"])
def api_sentiment():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text provided"}), 400
    try:
        classifier = get_pipeline()
        res = classifier(text[:1000])
        return jsonify(res[0])
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # For dev only - use gunicorn for production
    app.run(debug=True, host="0.0.0.0", port=5000)
