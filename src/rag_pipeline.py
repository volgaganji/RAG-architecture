import os
import json
import re
import pickle
from typing import List, Tuple, Dict, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import streamlit as st
from bs4 import BeautifulSoup
import nltk
nltk.download('punkt')
from nltk.tokenize import word_tokenize

SEED = 42
np.random.seed(SEED)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
HF_GEN_MODEL = "google/flan-t5-small"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 5
EMBEDDINGS_PATH = "embeddings.npy"
FAISS_INDEX_PATH = "faiss_index.bin"
DOCSTORE_PATH = "docstore.pkl"

def clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"http\S+", "", text)
    return text

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    tokens = text.split()
    if len(tokens) <= chunk_size:
        return [" ".join(tokens)]
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = tokens[start:end]
        chunks.append(" ".join(chunk))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks

def load_plain_texts_from_folder(folder: str, exts: Optional[List[str]] = None) -> Dict[str, str]:
    import glob
    if exts is None:
        exts = ["*.txt", "*.md"]
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    docs = {}
    for f in files:
        name = os.path.basename(f)
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            docs[name] = clean_text(fh.read())
    return docs

def load_nq_dataset(file_path: str) -> List[str]:
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            html_content = record.get("document_text", "") or record.get("document", "")
            soup = BeautifulSoup(html_content, "html.parser")
            plain_text = soup.get_text(separator=" ", strip=True)
            plain_text = clean_text(plain_text)
            data.append(plain_text)
    return data

def build_corpus_from_documents(docs: Dict[str, str]) -> Tuple[List[str], List[Tuple[str,int]]]:
    corpus = []
    meta = []
    for name, text in docs.items():
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            corpus.append(c)
            meta.append((name, i))
    return corpus, meta

class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.ids = []
    def add(self, vectors: np.ndarray, ids: List[int]):
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.ids.extend(ids)
    def search(self, vector: np.ndarray, k: int):
        faiss.normalize_L2(vector)
        dists, idxs = self.index.search(vector, k)
        return dists, idxs
    def save(self, path: str):
        faiss.write_index(self.index, path)
        with open(path + ".ids", "wb") as fh:
            pickle.dump(self.ids, fh)
    @classmethod
    def load(cls, path: str):
        idx = faiss.read_index(path)
        with open(path + ".ids", "rb") as fh:
            ids = pickle.load(fh)
        obj = cls(idx.d)
        obj.index = idx
        obj.ids = ids
        return obj

class RAGPipeline:
    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME, hf_gen_model: str = HF_GEN_MODEL):
        self.embedder = SentenceTransformer(embedding_model_name)
        self.embed_dim = self.embedder.get_sentence_embedding_dimension()
        self.store = FaissStore(self.embed_dim)
        self.corpus = []
        self.meta = []
        self.embeddings = None
        self.tokenizer = AutoTokenizer.from_pretrained(hf_gen_model)
        self.gen_model = AutoModelForSeq2SeqLM.from_pretrained(hf_gen_model)
        self.gen_pipeline = pipeline("text2text-generation", model=self.gen_model, tokenizer=self.tokenizer)

    def ingest_documents(self, docs: Dict[str, str], persist: bool = True):
        new_corpus, new_meta = build_corpus_from_documents(docs)
        if not new_corpus:
            return
        embeddings = self.embedder.encode(new_corpus, convert_to_numpy=True, show_progress_bar=True, batch_size=64)
        if self.embeddings is None:
            self.embeddings = embeddings
            self.corpus = new_corpus
            self.meta = new_meta
            ids = list(range(len(new_corpus)))
            self.store.add(embeddings, ids)
        else:
            start_id = len(self.corpus)
            self.corpus.extend(new_corpus)
            self.meta.extend(new_meta)
            ids = list(range(start_id, start_id + len(new_corpus)))
            self.store.add(embeddings, ids)
            self.embeddings = np.vstack([self.embeddings, embeddings])
        if persist:
            np.save(EMBEDDINGS_PATH, self.embeddings)
            self.store.save(FAISS_INDEX_PATH)
            with open(DOCSTORE_PATH, "wb") as fh:
                pickle.dump({"corpus": self.corpus, "meta": self.meta}, fh)

    def load_persisted(self):
        if os.path.exists(EMBEDDINGS_PATH) and os.path.exists(FAISS_INDEX_PATH) and os.path.exists(DOCSTORE_PATH):
            self.embeddings = np.load(EMBEDDINGS_PATH)
            self.store = FaissStore.load(FAISS_INDEX_PATH)
            with open(DOCSTORE_PATH, "rb") as fh:
                d = pickle.load(fh)
                self.corpus = d["corpus"]
                self.meta = d["meta"]

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, Tuple[str,int], float]]:
        if not self.corpus:
            return []
        qvec = self.embedder.encode([query], convert_to_numpy=True)
        dists, idxs = self.store.search(qvec, top_k)
        results = []
        for dist, idx in zip(dists[0], idxs[0]):
            if idx < 0 or idx >= len(self.corpus):
                continue
            results.append((self.corpus[idx], self.meta[idx], float(dist)))
        return results

    def generate(self, query: str, retrieved: List[Tuple[str, Tuple[str,int], float]], max_length: int = 128) -> str:
        context = "\n\n".join([r[0] for r in retrieved])
        prompt = f"Context: {context}\n\nQuestion: {query}\nAnswer:"
        out = self.gen_pipeline(prompt, max_length=max_length, do_sample=False)[0]["generated_text"]
        return out.strip()

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def f1_score(pred: str, gold: str) -> float:
    pred_tokens = word_tokenize(normalize_answer(pred))
    gold_tokens = word_tokenize(normalize_answer(gold))
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1
    match = 0
    for t in gold_tokens:
        if common.get(t, 0) > 0:
            match += 1
            common[t] -= 1
    if match == 0:
        return 0.0
    precision = match / len(pred_tokens)
    recall = match / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(pred) == normalize_answer(gold))

def evaluate_on_dataset(rag: RAGPipeline, dataset: List[Dict], top_k: int = TOP_K, max_eval: int = 100) -> Dict:
    import pandas as pd
    results = []
    for i, item in enumerate(dataset):
        if i >= max_eval:
            break
        q = item.get("question") or item.get("question_text") or ""
        golds = item.get("answers", []) if isinstance(item.get("answers", []), list) else []
        retrieved = rag.retrieve(q, top_k=top_k)
        pred = rag.generate(q, retrieved)
        if golds:
            scores = [f1_score(pred, g) for g in golds]
            ems = [exact_match(pred, g) for g in golds]
            best_f1 = max(scores)
            best_em = max(ems)
        else:
            best_f1 = 0.0
            best_em = 0
        results.append({"question": q, "prediction": pred, "gold": golds, "f1": best_f1, "em": best_em})
    df = pd.DataFrame(results)
    return {"f1": df["f1"].mean(), "em": df["em"].mean(), "details": df}

def streamlit_app():
    st.set_page_config(page_title="RAG Chatbot", layout="wide")
    st.title("RAG Chatbot")
    data_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    if "rag" not in st.session_state:
        st.session_state.rag = None
        st.session_state.auto_loaded = False
    def auto_ingest_if_needed(rag):
        if rag is None:
            return rag
        try:
            rag.load_persisted()
            if rag.embeddings is not None and rag.corpus:
                return rag
        except Exception:
            pass
        docs = {}
        if os.path.exists(data_folder):
            for fname in os.listdir(data_folder):
                fpath = os.path.join(data_folder, fname)
                if not os.path.isfile(fpath):
                    continue
                lower = fname.lower()
                try:
                    if lower.endswith(".txt") or lower.endswith(".md"):
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                            docs[fname] = clean_text(fh.read())
                    elif lower.endswith(".jsonl"):
                        texts = load_nq_dataset(fpath)
                        for i, t in enumerate(texts):
                            docs[f"{fname}_{i}"] = t
                except Exception:
                    continue
        if docs:
            rag.ingest_documents(docs, persist=True)
        return rag
    if st.button("Initialize RAG") or (not st.session_state.auto_loaded):
        if st.session_state.rag is None:
            st.session_state.rag = RAGPipeline()
        if not st.session_state.auto_loaded:
            st.session_state.rag = auto_ingest_if_needed(st.session_state.rag)
            st.session_state.auto_loaded = True
        st.success("RAG initialized and data loaded")
    st.markdown("Upload text files (txt, md) or a JSONL NQ export (optional)")
    uploaded = st.file_uploader("Drag and drop files or use Browse files", accept_multiple_files=True, type=["txt","md","jsonl"])
    if uploaded and st.session_state.rag is not None:
        docs = {}
        for f in uploaded:
            name = f.name
            content = f.read().decode("utf-8", errors="ignore")
            if name.lower().endswith(".jsonl"):
                for line in content.splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    doctxt = obj.get("document_text") or obj.get("document") or ""
                    docs[f"{name}_{len(docs)}"] = clean_text(BeautifulSoup(doctxt, "html.parser").get_text(separator=" ", strip=True))
            else:
                docs[name] = clean_text(content)
        st.session_state.rag.ingest_documents(docs)
        st.success(f"Ingested {len(docs)} uploaded documents")
    query = st.text_input("Enter your question")
    if st.button("Ask") and query and st.session_state.rag is not None:
        retrieved = st.session_state.rag.retrieve(query)
        for i, r in enumerate(retrieved):
            st.markdown(f"**Context {i+1}** Source: {r[1][0]} chunk_id:{r[1][1]} score:{r[2]:.4f}")
            st.write(r[0])
        answer = st.session_state.rag.generate(query, retrieved)
        st.markdown("### Answer")
        st.write(answer)
    if st.button("Save Persisted Artifacts") and st.session_state.rag is not None:
        if st.session_state.rag.embeddings is not None:
            np.save(EMBEDDINGS_PATH, st.session_state.rag.embeddings)
        st.session_state.rag.store.save(FAISS_INDEX_PATH)
        with open(DOCSTORE_PATH, "wb") as fh:
            pickle.dump({"corpus": st.session_state.rag.corpus, "meta": st.session_state.rag.meta}, fh)
        st.success("Saved embeddings, FAISS index, and docstore")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus_folder", type=str, default=None)
    parser.add_argument("--nq_jsonl", type=str, default=None)
    parser.add_argument("--run_streamlit", action="store_true")
    args = parser.parse_args()
    if args.run_streamlit:
        streamlit_app()
    else:
        rag = RAGPipeline()
        if args.corpus_folder:
            docs = load_plain_texts_from_folder(args.corpus_folder)
            rag.ingest_documents(docs)
        if args.nq_jsonl:
            dataset_texts = load_nq_dataset(args.nq_jsonl)
            docs = {f"nq_{i}": t for i, t in enumerate(dataset_texts)}
            rag.ingest_documents(docs)
            print("Ingested", len(docs))
