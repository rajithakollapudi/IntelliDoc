from flask import Flask, request, jsonify, render_template
import numpy as np
import os
import time
import json
from pypdf import PdfReader

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache")
HISTORY_FILE = os.path.join(BASE_DIR, "chat_history.json")
CHUNK_SIZE = 300

os.makedirs(CACHE_DIR, exist_ok=True)

from google import genai
client = genai.Client(api_key=GEMINI_API_KEY)

chunks = []
chunk_embeddings = None
current_filename = ""

# ── Embedding ──────────────────────────────────────────────────────────────
def embed_with_retry(text_input, retries=5):
    for attempt in range(retries):
        try:
            result = client.models.embed_content(model="gemini-embedding-001", contents=text_input)
            return np.array(result.embeddings[0].values)
        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                wait = 2 ** attempt
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Embedding failed after all retries.")

# ── Cache helpers ──────────────────────────────────────────────────────────
def cache_paths(pdf_path):
    name = os.path.splitext(os.path.basename(pdf_path))[0]
    return (
        os.path.join(CACHE_DIR, f"{name}_chunks.json"),
        os.path.join(CACHE_DIR, f"{name}_embeddings.npy")
    )

def process_pdf(path):
    global chunks, chunk_embeddings, current_filename
    current_filename = os.path.basename(path)
    chunks_file, embs_file = cache_paths(path)

    # Load from cache if already embedded
    if os.path.exists(chunks_file) and os.path.exists(embs_file):
        print(f"Loading cached embeddings for '{current_filename}'...")
        with open(chunks_file) as f:
            chunks = json.load(f)
        chunk_embeddings = np.load(embs_file)
        print(f"Loaded {len(chunks)} chunks from cache. Ready instantly!\n")
        return

    # Fresh embedding
    print(f"Processing '{current_filename}'...")
    reader = PdfReader(path)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunks = [" ".join(words[i:i+CHUNK_SIZE]) for i in range(0, len(words), CHUNK_SIZE)]
    print(f"Created {len(chunks)} chunks. Embedding...")

    embs = []
    for i, chunk in enumerate(chunks):
        embs.append(embed_with_retry(chunk))
        if (i + 1) % 10 == 0:
            print(f"  Embedded {i+1}/{len(chunks)}")
            time.sleep(0.5)
    chunk_embeddings = np.array(embs)

    # Save to cache
    with open(chunks_file, "w") as f:
        json.dump(chunks, f)
    np.save(embs_file, chunk_embeddings)
    print(f"Saved to cache. Done!\n")

# ── Chat history helpers ───────────────────────────────────────────────────
def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []

def append_history(role, content, sources=None):
    history = load_history()
    history.append({"role": role, "content": content, "sources": sources or []})
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

# ── Retrieval ──────────────────────────────────────────────────────────────
def retrieve(query, top_k=3):
    qv = embed_with_retry(query)
    scores = chunk_embeddings @ qv / (
        np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(qv) + 1e-10
    )
    return [chunks[i] for i in np.argsort(scores)[::-1][:top_k]]

# ── Startup ────────────────────────────────────────────────────────────────
print(f"✦ AuraDoc ready at http://localhost:5000\n")

# ── Routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", chunk_count=len(chunks), filename=current_filename or "")

@app.route("/history")
def get_history():
    return jsonify(load_history())

@app.route("/clear_history", methods=["POST"])
def clear_history():
    with open(HISTORY_FILE, "w") as f:
        json.dump([], f)
    return jsonify({"ok": True})

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400
    save_path = os.path.join(CACHE_DIR, f.filename)
    f.save(save_path)
    try:
        process_pdf(save_path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"chunk_count": len(chunks), "filename": current_filename})

@app.route("/ask", methods=["POST"])
def ask_route():
    question = request.json.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question"}), 400
    if not chunks:
        return jsonify({"error": "No document loaded. Please upload a PDF first."}), 400
    try:
        context_chunks = retrieve(question)
        context = "\n\n".join(context_chunks)
        prompt = f"""Use the context below to answer the question accurately and concisely.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        answer = resp.text
        append_history("user", question)
        append_history("assistant", answer, context_chunks)
        return jsonify({"answer": answer, "sources": context_chunks})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/debug")
def debug():
    return jsonify({
        "total_chunks": len(chunks),
        "sample_chunks": chunks[:3],
        "empty_chunks": sum(1 for c in chunks if len(c.strip()) < 10)
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port, threaded=True)
