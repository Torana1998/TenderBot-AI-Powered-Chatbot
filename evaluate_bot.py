import json
import pandas as pd
from query_tender import build_chain
from build_chroma import build_chroma
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer, util
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from Levenshtein import distance as levenshtein_distance
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

#Load eval questions
with open("eq.jsonl", "r") as f:
    eval_data = [json.loads(line.strip()) for line in f]

#Load documents
with open("parsed_documents.jsonl", "r") as f:
    documents = [json.loads(line.strip()) for line in f]

#Build DB and Chain
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = build_chroma(documents, persist_directory="chroma_store")
chain, retriever = build_chain(db)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smooth = SmoothingFunction()

def jaccard_similarity(str1, str2):
    set1 = set(str1.lower().split())
    set2 = set(str2.lower().split())
    if not set1 and not set2:
        return 1.0
    return len(set1 & set2) / len(set1 | set2)

results = []
for item in eval_data:
    question = item["question"]
    ground_truth = item["ground_truth"]
    try:
        response = chain.invoke({"question": question})
        gt = ground_truth.strip()
        res = response.strip()

        #Exact match
        exact = "Yes" if gt.lower() in res.lower() else "No"

        #Cosine similarity
        gt_emb = embedder.encode(gt, convert_to_tensor=True)
        res_emb = embedder.encode(res, convert_to_tensor=True)
        cosine_sim = util.cos_sim(gt_emb, res_emb).item()

        #BLEU score (1-gram up to 4-gram)
        bleu = sentence_bleu([gt.split()], res.split(), smoothing_function=smooth.method1)

        #ROUGE-L
        rouge_l = rouge.score(gt, res)['rougeL'].fmeasure

        #Jaccard
        jaccard = jaccard_similarity(gt, res)

        #Levenshtein distance (normalized)
        lev_dist = levenshtein_distance(gt, res)
        max_len = max(len(gt), len(res), 1)
        lev_score = 1 - lev_dist / max_len

        results.append({
            "question": question,
            "ground_truth": gt,
            "response": res,
            "exact_match": exact,
            "cosine_similarity": round(cosine_sim, 4),
            "bleu_score": round(bleu, 4),
            "rougeL": round(rouge_l, 4),
            "jaccard": round(jaccard, 4),
            "levenshtein_sim": round(lev_score, 4)
        })

    except Exception as e:
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "response": f"Error: {e}",
            "exact_match": "Error",
            "cosine_similarity": 0.0,
            "bleu_score": 0.0,
            "rougeL": 0.0,
            "jaccard": 0.0,
            "levenshtein_sim": 0.0
        })

# Export to CSV
df = pd.DataFrame(results)
df.to_csv("chatbot_eval_results_ful_tinyllama.csv", index=False)
print("Evaluation completed. Saved to chatbot_eval_results_full.csv")