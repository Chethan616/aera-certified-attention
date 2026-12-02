"""Extract text from every PDF in D:/CAP/papers into D:/CAP/research/notes/text/<name>.txt and check titles.
Usage: python -I extract_text.py"""
import csv, os, re, sys
import pymupdf

ROOT = r"D:\CAP"
PAPERS = os.path.join(ROOT, "papers")
OUT = os.path.join(ROOT, "research", "notes", "text")
os.makedirs(OUT, exist_ok=True)

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

rows = list(csv.DictReader(open(os.path.join(PAPERS, "index.csv"), encoding="utf-8")))
bad = 0
for r in rows:
    path = os.path.join(PAPERS, r["file"])
    if not os.path.exists(path):
        print("MISSING", r["file"]); bad += 1; continue
    doc = pymupdf.open(path)
    text = "\n".join(page.get_text() for page in doc)
    name = os.path.splitext(os.path.basename(path))[0]
    open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8").write(text)
    head = norm(text[:4000])
    title_words = [w for w in re.findall(r"[A-Za-z]{4,}", r["title"])][:4]
    ok = all(norm(w) in head for w in title_words)
    print(f"{'OK ' if ok else 'CHK'} {doc.page_count:3d}p {len(text)//1000:4d}k  {name}")
    bad += (not ok)
print("title-check problems:", bad)
