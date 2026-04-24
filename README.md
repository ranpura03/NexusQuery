# 🧠 NexusQuery v3 — Enterprise RAG Intelligence

> Chat with your PDFs using state-of-the-art Retrieval Augmented Generation (RAG).  
> Zero hallucinations. Every answer is grounded with source citations.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=flat&logo=flask&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=flat)
![Groq](https://img.shields.io/badge/LLM-llama--3.3--70b-8B5CF6?style=flat)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-FF6B35?style=flat)

---

## 🚀 What it does

Upload any PDF and instantly ask questions about it. The AI reads, understands,
and answers from your document — not from the internet. Every response includes
the exact page and source it came from.

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq · llama-3.3-70b-versatile |
| Embeddings | HuggingFace · all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| Keyword Search | BM25 Okapi |
| Retrieval | Hybrid Semantic + Keyword (RRF fusion) |
| Backend | Python · Flask · LangChain |
| Frontend | Vanilla JS · Marked.js · jsPDF |

---

## ✨ Features

- 📄 Multi-PDF upload and querying
- 🔍 Hybrid FAISS + BM25 retrieval for maximum accuracy
- 💬 AI suggests 3 follow-up questions after every answer
- 📋 One-click document summarization
- 💡 Key insights extractor (top 5 insights from any PDF)
- 🌐 Multi-language responses (Hindi, Spanish, French, Arabic and more)
- 🕑 Chat history with save, reload and search
- 📥 Export full conversation as PDF
- 📋 One-click copy on every AI response
- 🌙 Dark / Light mode toggle
- 🪙 Token usage counter per query
- ☰ Collapsible sidebar

---

## 🏃 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/nexusquery.git
cd nexusquery
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
python app.py
# Open → http://localhost:5000
```

Get your free Groq API key at → https://console.groq.com

---

## 🏗️ Architecture