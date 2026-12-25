import csv, time
from pathlib import Path
from google.genai import errors
import rag

chunks = rag.load_chunks()
vectors = rag.embed([c["text"] for c in chunks])
rows = list(csv.DictReader(open("questions.csv", encoding="utf-8")))

out = Path("results.csv")
fields = ["question", "page_found", "seconds", "answer", "correct"]
done = []
if out.exists():
    with out.open(encoding="utf-8") as f:
        done = list(csv.DictReader(f))
asked = {r["question"] for r in done}

def ask(question):
    while True:
        try:
            start = time.time()
            found = rag.search(question, chunks, vectors)
            reply = rag.answer(question, found)
            return found, reply, round(time.time() - start, 2)
        except errors.ServerError:
            print("Gemini is busy, retrying in 60 seconds...")
            time.sleep(60)

with out.open("a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if not done:
        writer.writeheader()
    for row in rows:
        if row["question"] in asked:
            continue
        found, reply, seconds = ask(row["question"])
        hit = any(c["file"] == row["file"] and c["page"] == int(row["page"])
                  for c in found)
        result = {"question": row["question"], "page_found": int(hit),
                  "seconds": seconds, "answer": reply, "correct": ""}
        writer.writerow(result)
        f.flush()
        done.append(result)
        print(len(done), "of", len(rows), "page found:", hit)
        time.sleep(15)

print("Correct page in top 4:",
      sum(int(r["page_found"]) for r in done), "of", len(done))
print("Average seconds:",
      round(sum(float(r["seconds"]) for r in done) / len(done), 2))