import json
import pandas as pd
import re
from collections import Counter
from pathlib import Path
from itertools import combinations
from tqdm import tqdm
import math
import spacy

INPUT_FILE = "parsed_documents.jsonl"
OUTPUT_DIR = "outputs"
OUTPUT_FILE = Path(OUTPUT_DIR) / "entity_aspect_results.csv"

nlp = spacy.load("en_core_web_sm", disable=["ner"])
Path(OUTPUT_DIR).mkdir(exist_ok=True)

# words that often indicate "aspects" in engineering/tender text
ASPECT_KEYWORDS = {
    "submit", "approval", "approved", "design", "install", "installation",
    "inspection", "testing", "delivery", "handover", "fabrication",
    "method", "procedure", "plan", "risk", "safety", "schedule", "delay",
    "material", "quality", "drawing", "specification", "compliance"
}

def yield_docs(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            text = data.get("content", "").strip()
            if text:
                yield text

def tokenize_phrases(text):
    doc = nlp(text)
    nps = [chunk.text.lower().strip() for chunk in doc.noun_chunks if 1 <= len(chunk.text.split()) <= 5]
    return nps

def build_pmi(candidates):
    noun_counts = Counter()
    co_counts = Counter()
    total = 0
    for nps in candidates:
        noun_counts.update(nps)
        total += len(nps)
        for np1, np2 in combinations(set(nps), 2):
            key = tuple(sorted([np1, np2]))
            co_counts[key] += 1
    pmi = {}
    for (a, b), c_ab in co_counts.items():
        if noun_counts[a] > 1 and noun_counts[b] > 1:
            val = math.log2((c_ab * total) / (noun_counts[a] * noun_counts[b] + 1e-9))
            pmi[(a, b)] = round(val, 3)
    return noun_counts, pmi

def extract_entity_aspect_pairs(text):
    pairs = []
    sentences = re.split(r"[.;:\n]", text)
    for sent in sentences:
        tokens = re.findall(r"\b[a-zA-Z][a-zA-Z\-]+\b", sent.lower())
        if not tokens:
            continue
        aspects = [t for t in tokens if t in ASPECT_KEYWORDS]
        doc = nlp(sent)
        nouns = [chunk.text.lower() for chunk in doc.noun_chunks]
        for n in nouns:
            for a in aspects:
                pairs.append((n, a, sent.strip()))
    return pairs

def main():
    print("Starting fallback Entity & Aspect Mining...")
    texts = list(yield_docs(INPUT_FILE))
    if not texts:
        print("No text found in JSONL.")
        return

    noun_phrases = [tokenize_phrases(t) for t in tqdm(texts, desc="Extracting noun phrases")]
    noun_counts, pmi_scores = build_pmi(noun_phrases)

    results = []
    for t in tqdm(texts, desc="Finding entity-aspect pairs"):
        for e, a, ctx in extract_entity_aspect_pairs(t):
            freq = noun_counts.get(e, 0)
            pmi = pmi_scores.get(tuple(sorted([e, a])), 0)
            results.append({
                "Entity": e,
                "Aspect": a,
                "Frequency": freq,
                "PMI": pmi,
                "Context": ctx[:200]
            })

    if not results:
        print("No entity–aspect matches found. Try expanding ASPECT_KEYWORDS.")
        return

    df = pd.DataFrame(results)
    df = df.groupby(["Entity", "Aspect"], as_index=False).agg({
        "Frequency": "sum",
        "PMI": "mean",
        "Context": "first"
    }).sort_values(by="Frequency", ascending=False)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Results saved to {OUTPUT_FILE.resolve()}")

if __name__ == "__main__":
    main()