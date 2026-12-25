import csv, rag

chunks = rag.load_chunks()
vectors = rag.embed([c["text"] for c in chunks])
rows = list(csv.DictReader(open("questions.csv", encoding="utf-8")))
clean = lambda name: name.replace("_", " ")

hits = 0
for r in rows:
    found = rag.search(r["question"], chunks, vectors)
    hits += any(clean(c["file"]) == clean(r["file"])
                and c["page"] == int(r["page"]) for c in found)
print(hits, "of", len(rows))