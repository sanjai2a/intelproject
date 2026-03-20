from flask import Flask, request, jsonify, render_template
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import nltk
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
import PyPDF2
import re
import os
import importlib.util


def ensure_nltk_resource(resource_path, download_name):
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


ensure_nltk_resource('tokenizers/punkt', 'punkt')
ensure_nltk_resource('corpora/stopwords', 'stopwords')

try:
    ensure_nltk_resource('tokenizers/punkt_tab/english', 'punkt_tab')
except Exception:
    pass

app = Flask(__name__)

MODEL_NAME = os.getenv("SUMMARIZATION_MODEL", "facebook/bart-large-cnn")
summarizer = None
tokenizer = None
seq2seq_model = None
summarizer_unavailable = False
summarizer_error = None
summarization_mode = "pending"


def is_torch_available():
    return importlib.util.find_spec("torch") is not None


def format_system_note(mode, error_message):
    if mode == "extractive_fallback":
        return "Lightweight summary mode is active. Install PyTorch for transformer-level summaries."

    if error_message:
        return "Model backend warning detected."

    return "Full model summary mode is active."


def split_sentences(text):
    try:
        return sent_tokenize(text)
    except LookupError:
        for package in ('punkt', 'punkt_tab'):
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass

        try:
            return sent_tokenize(text)
        except LookupError:
            return [sentence.strip() for sentence in re.split(r'(?<=[.!?])\s+', text) if sentence.strip()]


def extractive_fallback_summary(text, min_words=50, max_words=130):
    sentences = split_sentences(text)

    if not sentences:
        return text.strip()

    selected_sentences = []
    total_words = 0

    for sentence in sentences:
        words = sentence.split()

        if not words:
            continue

        if total_words + len(words) > max_words and selected_sentences:
            break

        selected_sentences.append(sentence)
        total_words += len(words)

        if total_words >= min_words:
            break

    if not selected_sentences:
        return sentences[0].strip()

    return " ".join(selected_sentences).strip()


def tokenize_words(text):
    try:
        return nltk.word_tokenize(text.lower())
    except LookupError:
        for package in ('punkt', 'punkt_tab'):
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass

        try:
            return nltk.word_tokenize(text.lower())
        except LookupError:
            return re.findall(r'\b\w+\b', text.lower())


def get_stop_words():
    try:
        return set(stopwords.words('english'))
    except LookupError:
        try:
            nltk.download('stopwords', quiet=True)
            return set(stopwords.words('english'))
        except LookupError:
            return set()


def initialize_summarizer():
    global summarizer, tokenizer, seq2seq_model, summarizer_unavailable, summarizer_error, summarization_mode

    if summarizer_unavailable or summarizer is not None or (tokenizer is not None and seq2seq_model is not None):
        return

    if not is_torch_available():
        summarizer_unavailable = True
        summarization_mode = "extractive_fallback"
        summarizer_error = "PyTorch not available"
        return

    try:
        summarizer = pipeline("summarization", model=MODEL_NAME)
        summarization_mode = "transformers_pipeline"
        return
    except KeyError:
        pass
    except Exception as error:
        summarizer_error = str(error)

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        seq2seq_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        summarization_mode = "seq2seq_generate"
    except Exception as error:
        summarizer_unavailable = True
        summarization_mode = "extractive_fallback"
        if summarizer_error is None:
            summarizer_error = str(error)


def summarize_chunk(chunk):
    initialize_summarizer()

    if summarizer is not None:
        result = summarizer(
            chunk,
            max_length=130,
            min_length=50,
            do_sample=False
        )
        return result[0]['summary_text']

    if tokenizer is not None and seq2seq_model is not None:
        inputs = tokenizer(
            chunk,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        )

        generated_ids = seq2seq_model.generate(
            **inputs,
            max_length=130,
            min_length=50,
            do_sample=False
        )

        return tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return extractive_fallback_summary(chunk)


@app.route('/')
def home():
    return render_template('index.html')


def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content + " "
    return text


def clean_text(text):
    text = re.sub(r'[^a-zA-Z0-9.,\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def count_tokens(text):
    return len(text.split())


def compress_text(text):
    sentences = split_sentences(text)

    if not sentences:
        return ""

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len((current_chunk + sentence).split()) <= 400:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    summary = ""

    for chunk in chunks:
        summary += summarize_chunk(chunk) + " "

    return summary.strip()


def extract_keywords(text):
    stop_words = get_stop_words()
    words = tokenize_words(text)

    filtered_words = [
        word for word in words
        if word.isalnum() and word not in stop_words and len(word) > 3
    ]

    frequency = {}
    for word in filtered_words:
        frequency[word] = frequency.get(word, 0) + 1

    return sorted(frequency, key=frequency.get, reverse=True)[:10]


@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    if not file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Only PDF files are supported"}), 400

    text = extract_text_from_pdf(file)

    if not text:
        return jsonify({"error": "No text found in PDF"}), 400

    cleaned_text = clean_text(text)
    original_tokens = count_tokens(cleaned_text)

    compressed_text = compress_text(cleaned_text)
    compressed_tokens = count_tokens(compressed_text)

    reduction = ((original_tokens - compressed_tokens) / original_tokens) * 100 if original_tokens else 0
    tokens_saved = max(original_tokens - compressed_tokens, 0)

    keywords = extract_keywords(cleaned_text)
    summary_points = split_sentences(compressed_text)[:5] if compressed_text else []
    headline = summary_points[0] if summary_points else "No headline generated"

    response = {
        "document_profile": {
            "source_tokens": original_tokens,
            "brief_tokens": compressed_tokens,
            "tokens_saved": tokens_saved,
            "compression_percent": round(reduction, 2)
        },
        "insights": {
            "headline": headline,
            "policy_brief": compressed_text,
            "summary_points": summary_points,
            "key_terms": keywords
        },
        "system": {
            "summarization_mode": summarization_mode,
            "model": MODEL_NAME,
            "warning": summarizer_error,
            "note": format_system_note(summarization_mode, summarizer_error)
        }
    }

    return jsonify(response)


if __name__ == '__main__':
    app.run(debug=True)
