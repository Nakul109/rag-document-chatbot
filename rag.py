import pickle
import time
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from google import genai

client = genai.Client()
CACHE = Path("cache.pkl")

def load_chunks(folder="data", size=150, overlap=30):
    chunks = []
    for pdf in Path(folder).glob("*.pdf"):
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            words = (page.extract_text() or "").split()
            for i in range(0, len(words), size - overlap):
                text = " ".join(words[i:i + size])
                chunks.append({"file": pdf.name, "page": page_no, "text": text})
    return chunks

def embed(texts):
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    new = [t for t in dict.fromkeys(texts) if t not in cache]
    for i in range(0, len(new), 20):
        if i:
            time.sleep(15)  # stay within free limits
        batch = new[i:i + 20]
        result = client.models.embed_content(
            model="gemini-embedding-001", contents=batch)
        for text, e in zip(batch, result.embeddings):
            v = np.array(e.values)
            cache[text] = v / np.linalg.norm(v)
        CACHE.write_bytes(pickle.dumps(cache))  # save progress
        print(f"Embedded {i + len(batch)} of {len(new)}")
    return np.array([cache[t] for t in texts])

def search(question, chunks, vectors, k=4):
    scores = vectors @ embed([question])[0]
    best = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in best]

def answer(question, found):
    context = "\n\n".join(
        f"[{c['file']}, page {c['page']}] {c['text']}" for c in found)
    prompt = ("Answer using only the context. Mention the file and page. "
              "If the answer is not there, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    reply = client.models.generate_content(
        model="gemini-3.1-flash-lite", contents=prompt)
    return reply.text