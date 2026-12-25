# College Document Chatbot (RAG)

A web app that answers questions from PDF documents and shows the source file and page.

## How it works

1. `rag.py` reads each PDF page and splits the text into overlapping chunks of up to 150 words.
2. Gemini Embeddings turns the chunks into vectors, which are cached locally.
3. The question is embedded, and the 4 most similar chunks are found using cosine similarity.
4. A Gemini Flash-Lite model writes an answer using only those chunks.

**Tech:** Python, Gemini API, NumPy, pypdf, Streamlit

## Results

Tested on 50 questions over 6 PDFs (98 pages). The questions were AI-generated from the same documents.

| Measure | Result |
|---|---|
| Correct page in the top 4 chunks | 49 of 50 (98%) |
| Average time per question | 3.97 seconds |

## Screenshots

![Screenshot 1](screenshot1.png)

![Screenshot 2](screenshot2.png)

![Screenshot 3](screenshot3.png)

## Run it

```
python -m venv venv
venv\Scripts\activate
pip install google-genai pypdf numpy streamlit
set GEMINI_API_KEY=your_key
```

Put your PDFs in a folder named `Data`, then run:

```
streamlit run app.py
```

## Limitations

- Scanned (image-only) pages are not read.
- Answers can get details wrong, such as an exam paper's question number.
- Use only public documents, because their text is sent to the Gemini API.
