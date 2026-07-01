import streamlit as st
import numpy as np
import os
from pypdf import PdfReader
from google import genai

st.set_page_config(
    page_title="AuraDoc — AI Document Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;700&display=swap');

/* ── Root & Background ── */
:root {
    --purple: #8b5cf6;
    --pink:   #ec4899;
    --cyan:   #06b6d4;
    --blue:   #3b82f6;
    --dark:   #07070f;
    --card:   rgba(255,255,255,0.04);
    --border: rgba(255,255,255,0.08);
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--dark) !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 80% 60% at 20% -10%, rgba(139,92,246,0.18) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 80% 110%, rgba(6,182,212,0.14) 0%, transparent 55%),
        radial-gradient(ellipse 50% 40% at 50% 50%, rgba(236,72,153,0.06) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10,10,20,0.85) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* ── Main container ── */
.block-container {
    padding: 2rem 3rem !important;
    max-width: 900px;
    margin: auto;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    animation: fadeDown 0.8s ease both;
}

.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(139,92,246,0.2), rgba(6,182,212,0.2));
    border: 1px solid rgba(139,92,246,0.4);
    border-radius: 50px;
    padding: 0.3rem 1rem;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--cyan) !important;
    margin-bottom: 1rem;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.2rem;
    font-weight: 700;
    line-height: 1.1;
    background: linear-gradient(135deg, #fff 0%, var(--purple) 45%, var(--cyan) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    animation: glow-pulse 3s ease-in-out infinite alternate;
}

.hero-sub {
    color: rgba(180,180,210,0.7) !important;
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 300;
}

/* ── Status pill ── */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.3);
    border-radius: 50px;
    padding: 0.35rem 0.9rem;
    font-size: 0.8rem;
    color: var(--cyan) !important;
    margin: 0.5rem auto 1.5rem;
    animation: fadeUp 0.6s 0.4s ease both;
}

.dot {
    width: 7px; height: 7px;
    background: var(--cyan);
    border-radius: 50%;
    display: inline-block;
    animation: blink 1.4s infinite;
}

/* ── Chat messages ── */
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin: 0.8rem 0;
    animation: slideLeft 0.35s ease both;
}

.msg-user .bubble {
    background: linear-gradient(135deg, var(--purple), var(--pink));
    color: #fff !important;
    padding: 0.85rem 1.2rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 0.95rem;
    line-height: 1.55;
    box-shadow: 0 4px 24px rgba(139,92,246,0.3);
}

.msg-ai {
    display: flex;
    justify-content: flex-start;
    margin: 0.8rem 0;
    animation: slideRight 0.35s ease both;
}

.msg-ai .bubble {
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
    backdrop-filter: blur(12px);
    color: #e2e8f0 !important;
    padding: 0.85rem 1.2rem;
    border-radius: 18px 18px 18px 4px;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}

.avatar {
    width: 32px; height: 32px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem;
    flex-shrink: 0;
    margin: 0 0.5rem;
}

.avatar-ai {
    background: linear-gradient(135deg, var(--purple), var(--cyan));
}

.avatar-user {
    background: linear-gradient(135deg, var(--pink), var(--purple));
}

/* ── Source card ── */
.source-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-left: 3px solid var(--purple);
    border-radius: 10px;
    padding: 0.7rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.82rem;
    color: rgba(200,200,230,0.75) !important;
    transition: border-color 0.2s;
}

.source-card:hover { border-left-color: var(--cyan); }

/* ── Chat input override ── */
[data-testid="stChatInput"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(12px);
}

[data-testid="stChatInput"]:focus-within {
    border-color: rgba(139,92,246,0.5) !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.12) !important;
}

[data-testid="stChatInput"] textarea {
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Sidebar widgets ── */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px dashed rgba(139,92,246,0.4) !important;
    border-radius: 12px !important;
    transition: border-color 0.2s;
}

[data-testid="stFileUploader"]:hover {
    border-color: rgba(139,92,246,0.7) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--purple), var(--blue)) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: opacity 0.2s, transform 0.15s !important;
}

.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}

/* ── Progress bar ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--purple), var(--cyan)) !important;
    border-radius: 99px !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: rgba(139,92,246,0.4);
    border-radius: 99px;
}

/* ── Animations ── */
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(15px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes slideLeft {
    from { opacity: 0; transform: translateX(20px); }
    to   { opacity: 1; transform: translateX(0); }
}
@keyframes slideRight {
    from { opacity: 0; transform: translateX(-20px); }
    to   { opacity: 1; transform: translateX(0); }
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.25; }
}
@keyframes glow-pulse {
    from { filter: drop-shadow(0 0 8px rgba(139,92,246,0.0)); }
    to   { filter: drop-shadow(0 0 20px rgba(139,92,246,0.45)); }
}
@keyframes spin {
    to { transform: rotate(360deg); }
}

/* ── Thinking spinner ── */
.thinking {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    color: rgba(180,180,210,0.6) !important;
    font-size: 0.88rem;
    padding: 0.6rem 1rem;
}
.spinner {
    width: 16px; height: 16px;
    border: 2px solid rgba(139,92,246,0.2);
    border-top-color: var(--purple);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    display: inline-block;
}
</style>
""", unsafe_allow_html=True)

# ── Gemini client ────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)
CHUNK_SIZE = 100
DEFAULT_PDF = r"C:\Users\hp\Desktop\Rajitha\AIML Practice projects\Rag\STAAR Grade 5 Mathematics.pdf"

# ── Core RAG functions ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = "".join(page.extract_text() or "" for page in reader.pages)
    words = text.split()
    chunks = [" ".join(words[i:i+CHUNK_SIZE]) for i in range(0, len(words), CHUNK_SIZE)]

    bar = st.progress(0, text="✦ Embedding document...")
    embeddings = []
    for i, chunk in enumerate(chunks):
        result = client.models.embed_content(model="gemini-embedding-001", contents=chunk)
        embeddings.append(result.embeddings[0].values)
        bar.progress((i + 1) / len(chunks), text=f"✦ Embedding {i+1}/{len(chunks)} chunks")
    bar.empty()
    return chunks, np.array(embeddings)

def embed(text_input):
    result = client.models.embed_content(model="gemini-embedding-001", contents=text_input)
    return np.array(result.embeddings[0].values)

def retrieve(query, chunks, embs, top_k=3):
    qv = embed(query)
    scores = embs @ qv / (np.linalg.norm(embs, axis=1) * np.linalg.norm(qv) + 1e-10)
    return [chunks[i] for i in np.argsort(scores)[::-1][:top_k]]

def ask(question, chunks, embs):
    context = "\n\n".join(retrieve(question, chunks, embs))
    prompt = f"""Use the context below to answer the question accurately and concisely.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text, retrieve(question, chunks, embs)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:1rem 0 0.5rem'>
        <div style='font-family:Space Grotesk,sans-serif;font-size:1.3rem;font-weight:700;
                    background:linear-gradient(135deg,#8b5cf6,#06b6d4);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent'>
            ✦ AuraDoc
        </div>
        <div style='font-size:0.75rem;color:rgba(180,180,210,0.5);margin-top:0.2rem'>
            AI Document Intelligence
        </div>
    </div>
    <hr style='margin:0.8rem 0'>
    """, unsafe_allow_html=True)

    st.markdown("<p style='font-size:0.8rem;color:rgba(180,180,210,0.6);margin-bottom:0.4rem'>📂 DOCUMENT</p>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF", type="pdf", label_visibility="collapsed")

    if uploaded:
        tmp_path = os.path.join(os.path.dirname(DEFAULT_PDF), uploaded.name)
        with open(tmp_path, "wb") as f:
            f.write(uploaded.read())
        pdf_path = tmp_path
        st.success(f"Loaded: {uploaded.name}")
    else:
        pdf_path = DEFAULT_PDF
        st.info("Using: STAAR Grade 5 Mathematics.pdf")

    st.markdown("<hr>", unsafe_allow_html=True)

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
    <div style='margin-top:2rem;font-size:0.72rem;color:rgba(180,180,210,0.35);line-height:1.7'>
        Powered by Gemini 2.5 Flash<br>
        Embeddings via gemini-embedding-001<br>
        Built with Streamlit
    </div>
    """, unsafe_allow_html=True)

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <div class='hero-badge'>✦ Powered by Gemini AI</div>
    <h1 class='hero-title'>AuraDoc</h1>
    <p class='hero-sub'>Ask anything about your document. Get instant, intelligent answers.</p>
</div>
""", unsafe_allow_html=True)

# ── Load PDF ──────────────────────────────────────────────────────────────────
chunks, embs = load_pdf(pdf_path)

st.markdown(f"""
<div style='text-align:center'>
    <span class='status-pill'>
        <span class='dot'></span>
        {len(chunks)} chunks ready · Document loaded
    </span>
</div>
""", unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class='msg-user'>
            <div class='bubble'>{msg['content']}</div>
            <div class='avatar avatar-user'>👤</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='msg-ai'>
            <div class='avatar avatar-ai'>✦</div>
            <div class='bubble'>{msg['content']}</div>
        </div>""", unsafe_allow_html=True)
        if msg.get("sources"):
            with st.expander("View sources", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"<div class='source-card'><b>#{i}</b> {src}</div>", unsafe_allow_html=True)

# ── Chat input ────────────────────────────────────────────────────────────────
if question := st.chat_input("Ask a question about the document..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.markdown(f"""
    <div class='msg-user'>
        <div class='bubble'>{question}</div>
        <div class='avatar avatar-user'>👤</div>
    </div>""", unsafe_allow_html=True)

    thinking_placeholder = st.empty()
    thinking_placeholder.markdown("""
    <div class='msg-ai'>
        <div class='avatar avatar-ai'>✦</div>
        <div class='thinking'><span class='spinner'></span> Thinking...</div>
    </div>""", unsafe_allow_html=True)

    answer, sources = ask(question, chunks, embs)
    thinking_placeholder.empty()

    st.markdown(f"""
    <div class='msg-ai'>
        <div class='avatar avatar-ai'>✦</div>
        <div class='bubble'>{answer}</div>
    </div>""", unsafe_allow_html=True)

    with st.expander("View sources", expanded=False):
        for i, src in enumerate(sources, 1):
            st.markdown(f"<div class='source-card'><b>#{i}</b> {src}</div>", unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
