import numpy as np
import os
from pypdf import PdfReader
from google import genai
from google.genai import types

# --- Config ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
PDF_PATH = r"C:\Users\hp\Desktop\Rajitha\AIML Practice projects\Rag\STAAR Grade 5 Mathematics.pdf"
CHUNK_SIZE = 100

client = genai.Client(api_key=GEMINI_API_KEY)

# --- Step 1: Load PDF ---
reader = PdfReader(PDF_PATH)
text = ""
for page in reader.pages:
    text += page.extract_text() or ""

print(f"Extracted {len(text)} characters from PDF")

# --- Step 2: Chunk text ---
words = text.split()
chunks = [" ".join(words[i:i+CHUNK_SIZE]) for i in range(0, len(words), CHUNK_SIZE)]
print(f"Total chunks: {len(chunks)}")

# --- Step 3: Embed chunks ---
def embed(text_input):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text_input
    )
    return np.array(result.embeddings[0].values)

print("Embedding chunks...")
chunk_embeddings = np.array([embed(chunk) for chunk in chunks])
print("Embedding complete")

# --- Step 4: Retrieve relevant chunks ---
def retrieve(query, top_k=3):
    query_vec = embed(query)
    scores = chunk_embeddings @ query_vec / (
        np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_vec) + 1e-10
    )
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]

# --- Step 5: Answer with Gemini ---
def ask(question):
    context_chunks = retrieve(question)
    context = "\n\n".join(context_chunks)

    prompt = f"""Use the following context to answer the question.
If the answer is not in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}

Answer:"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

# --- Run ---
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or 'quit'): ").strip()
        if question.lower() == "quit":
            break
        print("\nAnswer:", ask(question))