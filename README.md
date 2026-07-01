# IntelliDoc — AI Document Intelligence

IntelliDoc is an AI-powered document Q&A web app. Upload any PDF and ask questions about it in plain English — IntelliDoc reads, understands, and answers using Google Gemini AI.

---

## Features

- Upload any PDF and ask questions instantly
- Answers grounded in your document — no hallucination
- Chat history saved across sessions
- Document embeddings cached — no re-processing on restart
- Modern animated UI built with Flask + HTML/CSS

---

## Demo

> Upload a PDF → Ask a question → Get an intelligent answer

![IntelliDoc Screenshot](screenshot.png)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| AI Model | Google Gemini 2.5 Flash |
| Embeddings | Gemini Embedding 001 |
| PDF Reading | pypdf |
| Vector Search | NumPy (cosine similarity) |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/IntelliDoc.git
cd IntelliDoc
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a Gemini API key

1. Go to [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Sign in with your Google account
3. Click **Create API Key**
4. Copy the key

### 4. Set your API key

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
```

**Mac / Linux:**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 5. Run the app

```bash
python server.py
```

Open your browser at **http://localhost:5000**

---

## How to Use

1. Click **Upload PDF** in the top right corner
2. Select any PDF file from your computer
3. Wait for IntelliDoc to process and index the document
4. Type your question in the chat box and press **Enter**
5. IntelliDoc answers based on your document content

---

## Project Structure

```
IntelliDoc/
├── server.py              # Flask backend + RAG logic
├── app.py                 # Streamlit version (alternative)
├── templates/
│   └── index.html         # Frontend UI
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes cache, PDFs, API keys
├── .env.example           # Example environment variables
└── README.md              # This file
```

---

## How It Works

```
PDF → Extract Text → Split into Chunks → Embed with Gemini
                                                ↓
User Question → Embed Question → Cosine Similarity → Top 3 Chunks
                                                ↓
                        Gemini 2.5 Flash → Grounded Answer
```

1. **Chunking** — PDF text is split into 300-word chunks
2. **Embedding** — Each chunk is converted to a vector using Gemini Embedding
3. **Retrieval** — User's question is compared to all chunks via cosine similarity
4. **Generation** — Top 3 matching chunks are sent to Gemini as context to generate the answer

---

## Notes

- First upload takes time depending on PDF size (embeddings are generated)
- Subsequent runs load from cache instantly
- Chat history is saved in `chat_history.json` locally
- Only PDF files are supported

---

## License

MIT License — free to use, modify, and distribute.
