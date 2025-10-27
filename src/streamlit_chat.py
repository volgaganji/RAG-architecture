# streamlit_chat.py
import os
import json
import re
import pickle
from typing import List, Tuple, Dict, Optional
import numpy as np
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.neighbors import NearestNeighbors
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline, AutoModel

try:
    import openai
except Exception:
    openai = None

# CONFIG
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_HF_PRIMARY = "google/flan-t5-large"
GEN_MODEL_HF_FALLBACK = "google/flan-t5-small"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
TOP_K = 6
EMBEDINGS_PATH = "embeddings.npy"
DOCSTORE_PATH = "docstore.pkl"
NN_INDEX_PATH = "nn_index.pkl"

def clean_text(s: str) -> str:
    if s is None:
        return ""
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"http\S+", "", s)
    return s

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    toks = text.split()
    if len(toks) <= size:
        return [" ".join(toks)]
    chunks = []
    i = 0
    while i < len(toks):
        j = min(i + size, len(toks))
        chunks.append(" ".join(toks[i:j]))
        if j == len(toks):
            break
        i = j - overlap
    return chunks

def load_nq_dataset(path: str) -> List[str]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            html = rec.get("document_text", "") or rec.get("document", "")
            txt = BeautifulSoup(html, "html.parser").get_text(separator=" ", strip=True)
            out.append(clean_text(txt))
    return out

class RAGLocal:
    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME, generator_hf: Optional[str] = None):
        self.embed_model_name = embed_model_name
        self.embed_tokenizer = None
        self.embed_model = None
        self.corpus: List[str] = []
        self.meta: List[Tuple[str,int]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.nn: Optional[NearestNeighbors] = None

        self.generator = None
        self.gen_model_name = generator_hf or GEN_MODEL_HF_PRIMARY
        self.openai_key = os.environ.get("OPENAI_API_KEY", None)
        self._init_generator()

    def _init_generator(self):
        if self.openai_key and openai is not None:
            openai.api_key = self.openai_key
            self.generator = "openai"
            return
        try:
            tok = AutoTokenizer.from_pretrained(self.gen_model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.gen_model_name)
            self.generator = pipeline("text2text-generation", model=model, tokenizer=tok)
        except Exception:
            try:
                tok = AutoTokenizer.from_pretrained(GEN_MODEL_HF_FALLBACK)
                model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_HF_FALLBACK)
                self.gen_model_name = GEN_MODEL_HF_FALLBACK
                self.generator = pipeline("text2text-generation", model=model, tokenizer=tok)
            except Exception:
                self.generator = None

    def _ensure_embedder(self):
        if self.embed_model is None:
            self.embed_tokenizer = AutoTokenizer.from_pretrained(self.embed_model_name)
            self.embed_model = AutoModel.from_pretrained(self.embed_model_name)

    def _embed_texts(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        self._ensure_embedder()
        import torch
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            encoded = self.embed_tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
            with torch.no_grad():
                out = self.embed_model(**encoded, return_dict=True)
                last = out.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(last.dtype)
                summed = (last * mask).sum(1)
                counts = mask.sum(1).clamp(min=1)
                mean_pooled = (summed / counts).cpu().numpy()
                norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                mean_pooled = mean_pooled / norms
                all_embs.append(mean_pooled)
        return np.vstack(all_embs)

    def persist(self):
        if self.embeddings is not None:
            np.save(EMBEDINGS_PATH, self.embeddings)
        with open(DOCSTORE_PATH, "wb") as fh:
            pickle.dump({"corpus": self.corpus, "meta": self.meta}, fh)
        with open(NN_INDEX_PATH, "wb") as fh:
            pickle.dump(self.nn, fh)

    def load_persisted(self):
        try:
            if os.path.exists(EMBEDINGS_PATH) and os.path.exists(DOCSTORE_PATH) and os.path.exists(NN_INDEX_PATH):
                self.embeddings = np.load(EMBEDINGS_PATH)
                with open(DOCSTORE_PATH, "rb") as fh:
                    d = pickle.load(fh)
                    self.corpus = d["corpus"]
                    self.meta = d["meta"]
                with open(NN_INDEX_PATH, "rb") as fh:
                    self.nn = pickle.load(fh)
        except Exception:
            self.embeddings = None
            self.corpus = []
            self.meta = []
            self.nn = None

    def ingest_documents(self, docs: Dict[str, str], persist: bool = True):
        new_chunks = []
        new_meta = []
        for name, text in docs.items():
            for i, c in enumerate(chunk_text(text)):
                new_chunks.append(c)
                new_meta.append((name, i))
        if not new_chunks:
            return
        new_embs = self._embed_texts(new_chunks)
        if self.embeddings is None:
            self.corpus = new_chunks
            self.meta = new_meta
            self.embeddings = new_embs
        else:
            self.corpus.extend(new_chunks)
            self.meta.extend(new_meta)
            self.embeddings = np.vstack([self.embeddings, new_embs])
        self.nn = NearestNeighbors(n_neighbors=min(TOP_K, len(self.corpus)), metric="cosine")
        self.nn.fit(self.embeddings)
        if persist:
            self.persist()

    def retrieve(self, query: str, k: int = TOP_K) -> List[Tuple[str, Tuple[str,int], float]]:
        if not self.corpus or self.nn is None:
            return []
        qvec = self._embed_texts([query])
        dists, idxs = self.nn.kneighbors(qvec, n_neighbors=min(k, len(self.corpus)))
        results = []
        for dist, idx in zip(dists[0], idxs[0]):
            sim = 1.0 - float(dist)
            results.append((self.corpus[idx], self.meta[idx], sim))
        return results

    def generate_local(self, query: str, retrieved: List[Tuple[str, Tuple[str,int], float]]) -> str:
        if self.generator is None:
            return "No local generator available."
        context = "\n\n".join([f"[{i+1}] {meta[0]} chunk:{meta[1]}: {text}" for i,(text,meta,sim) in enumerate(retrieved)])
        prompt = (
            "You are an expert assistant. Answer the question using ONLY the provided context. "
            "If the answer cannot be found in the context, reply: I don't know. "
            "Give a concise factual answer (1-3 sentences) and then list the sources used in format: Source: <filename> chunk:<id>.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )
        out = self.generator(prompt, max_length=200, do_sample=False)[0]["generated_text"]
        return out.strip()

    def generate_openai(self, query: str, retrieved: List[Tuple[str, Tuple[str,int], float]]) -> str:
        if openai is None or not self.openai_key:
            return "OpenAI not configured or openai package not installed."
        context = "\n\n".join([f"[{i+1}] {meta[0]} chunk:{meta[1]}: {text}" for i,(text,meta,sim) in enumerate(retrieved)])
        prompt = (
            "Answer the question using ONLY the provided context. If you cannot find the answer in the context, reply 'I don't know'. "
            "Be concise and cite sources in the format: Source: <filename> chunk:<id>.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role":"user","content":prompt}],
            temperature=0.0,
            max_tokens=400,
        )
        return resp.choices[0].message["content"].strip()

    def generate(self, query: str, retrieved: List[Tuple[str, Tuple[str,int], float]]) -> str:
        if not retrieved:
            return "I could not find relevant information in the documents."
        if self.generator is None:
            top_text, top_meta, top_sim = retrieved[0]
            return f"{top_text}\n\nSource: {top_meta[0]} chunk:{top_meta[1]}"
        if self.openai_key and openai is not None:
            try:
                return self.generate_openai(query, retrieved)
            except Exception:
                pass
        return self.generate_local(query, retrieved)

def auto_ingest_from_data(rag: RAGLocal, data_dir: str):
    docs = {}
    if not os.path.exists(data_dir):
        return
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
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

# Minimal UI
st.set_page_config(page_title="Document Chatbot", layout="centered")
st.title("Document Chatbot")

if "rag" not in st.session_state:
    st.session_state.rag = RAGLocal()
    st.session_state.rag.load_persisted()
    if not st.session_state.rag.corpus:
        auto_ingest_from_data(st.session_state.rag, DATA_DIR)

query = st.text_input("", placeholder="Ask a question about the documents")
if st.button("Ask") and query:
    retrieved = st.session_state.rag.retrieve(query, k=TOP_K)
    answer = st.session_state.rag.generate(query, retrieved)
    st.markdown("### Answer")
    st.write(answer)
    st.markdown("### Sources")
    for i, (text, meta, sim) in enumerate(retrieved):
        st.write(f"Source {i+1}: {meta[0]} chunk:{meta[1]} score:{sim:.4f}")
