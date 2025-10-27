Project Overview

This project implements a Retrieval-Augmented Generation (RAG) chatbot that answers questions using information extracted from large unstructured text collections.
It retrieves the most relevant document chunks via semantic search and generates grounded answers using transformer-based language models.

Problem Statement

Users struggle to extract precise answers from large knowledge bases or document repositories.
Goal: build and deploy a chatbot that retrieves relevant context and generates accurate, cited answers.



Key Skills & Concepts

NLP & Text Preprocessing: tokenization, cleaning, chunking, HTML parsing

Feature Engineering: transformer-based embeddings

RAG Pipeline: retrieval → augmentation → generation

Vector Search: cosine-similarity nearest-neighbor retrieval

Model Integration: Hugging Face Transformers, optional OpenAI API

Explainability: citation of retrieved sources

Deployment: Streamlit app, portable for AWS EC2




Dataset

Natural Questions (NQ) — Google’s open-domain Q&A dataset (~323 k queries with Wikipedia passages).
In this project, NQ JSONL files (or custom .txt files) are ingested, cleaned, and chunked into semantically coherent segments for embedding and retrieval.

Run the App

cd src
python -m streamlit run streamlit_chat.py


Author

VOLGA GANJI