"""
╔══════════════════════════════════════════════════════════════════╗
║          NexusQuery: Enterprise RAG Intelligence v3               ║
║          Senior AI & MLOps Engineer Portfolio Project             ║
╚══════════════════════════════════════════════════════════════════╝
NEW FEATURES v3:
  ✓ Chat History (save/reload past conversations)
  ✓ Document Summary (auto-summarize any PDF in 1 click)
  ✓ Key Insights Extractor (top 5 insights from any PDF)
  ✓ Follow-up Questions (AI suggests 3 related questions)
  ✓ Language Support (answer in Hindi, Spanish, French, etc.)
  ✓ Token Usage Counter
  ✓ Chat History Search & Management
  ✓ Dark/Light Mode Toggle (frontend)
  ✓ Copy Answer Button (frontend)
  ✓ Typing Animation (frontend)
  ✓ Export Chat as PDF (frontend)
"""

import os, json, time, hashlib, logging
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from flask import Flask, request, jsonify, render_template, session
from werkzeug.utils import secure_filename

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

# ── CONFIG ──────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = "llama-3.3-70b-versatile"

app = Flask(__name__)
app.secret_key = "nexusquery-secret-2024-change-in-prod"

BASE_DIR         = Path(__file__).parent
UPLOAD_DIR       = BASE_DIR / "uploaded_docs"
FAISS_DIR        = BASE_DIR / "faiss_index"
META_FILE        = BASE_DIR / "doc_metadata.json"
CHAT_HISTORY_DIR = BASE_DIR / "chat_histories"

for d in [UPLOAD_DIR, FAISS_DIR, CHAT_HISTORY_DIR]:
    d.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf"}
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── GLOBAL STATE ─────────────────────────────────────────────────────
embedding_model = None
vector_store    = None
bm25_index      = None
bm25_docs       = []
all_chunks      = []

# ── EMBEDDING & VECTOR STORE ─────────────────────────────────────────
def load_embedding_model():
    global embedding_model
    if embedding_model is None:
        logger.info("Loading HuggingFace embedding model…")
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return embedding_model

def load_vector_store():
    global vector_store
    emb = load_embedding_model()
    if (FAISS_DIR / "index.faiss").exists():
        vector_store = FAISS.load_local(str(FAISS_DIR), emb, allow_dangerous_deserialization=True)
        _rebuild_bm25_from_metadata()
    return vector_store

def _rebuild_bm25_from_metadata():
    global bm25_index, bm25_docs, all_chunks
    if not META_FILE.exists(): return
    with open(META_FILE) as f:
        meta = json.load(f)
    texts = [c["text"] for c in meta.get("chunks", [])]
    if texts and BM25_AVAILABLE:
        bm25_index = BM25Okapi([t.lower().split() for t in texts])
        bm25_docs  = texts
        all_chunks = [Document(page_content=c["text"], metadata={"source": c["source"], "page": c["page"]})
                      for c in meta.get("chunks", [])]

def save_metadata(new_chunks, filename):
    existing = []
    if META_FILE.exists():
        with open(META_FILE) as f:
            existing = json.load(f).get("chunks", [])
    for c in new_chunks:
        existing.append({"text": c.page_content, "source": c.metadata.get("source", filename), "page": c.metadata.get("page", 0)})
    with open(META_FILE, "w") as f:
        json.dump({"chunks": existing, "updated": datetime.now().isoformat()}, f)

def allowed_file(fn): return "." in fn and fn.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def get_uploaded_docs():
    if not META_FILE.exists(): return []
    with open(META_FILE) as f:
        meta = json.load(f)
    seen, docs = set(), []
    for c in meta.get("chunks", []):
        src = c["source"]
        if src not in seen:
            seen.add(src)
            docs.append({"name": src, "chunks": sum(1 for x in meta["chunks"] if x["source"] == src)})
    return docs

# ── HYBRID RETRIEVAL ─────────────────────────────────────────────────
def hybrid_retrieve(query, k=5, doc_filter=None):
    if vector_store is None: return []
    semantic = vector_store.similarity_search(query, k=k*2)
    if doc_filter: semantic = [d for d in semantic if d.metadata.get("source") == doc_filter]

    bm25_results = []
    if BM25_AVAILABLE and bm25_index and bm25_docs:
        scores = bm25_index.get_scores(query.lower().split())
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k*2]
        bm25_results = [all_chunks[i] for i in top_idx if scores[i] > 0]
        if doc_filter: bm25_results = [d for d in bm25_results if d.metadata.get("source") == doc_filter]

    rrf, doc_map = {}, {}
    for rank, doc in enumerate(semantic):
        key = doc.page_content[:120]
        rrf[key] = rrf.get(key, 0) + 1/(61+rank)
        doc_map[key] = doc
    for rank, doc in enumerate(bm25_results):
        key = doc.page_content[:120]
        rrf[key] = rrf.get(key, 0) + 1/(61+rank)
        doc_map[key] = doc
    return [doc_map[k] for k in sorted(rrf, key=lambda x: rrf[x], reverse=True)[:k]]

# ── PROMPTS ──────────────────────────────────────────────────────────
GROUNDED_PROMPT = PromptTemplate(
    input_variables=["context", "question", "language"],
    template="""You are NexusQuery, an enterprise-grade AI assistant. You ONLY answer from the provided context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Write a DETAILED, COMPREHENSIVE answer (at least 3-5 paragraphs).
- Structure: overview → deep dive → key takeaways section → source citations.
- Use bullet points where helpful.
- Respond in {language}.
- If context lacks enough info, say: "The uploaded documents do not contain sufficient detail on this topic."

DETAILED ANSWER:""")

FOLLOWUP_PROMPT = PromptTemplate(
    input_variables=["question", "answer"],
    template="""Generate exactly 3 follow-up questions based on this Q&A.

Q: {question}
A (summary): {answer}

Return ONLY a JSON array of 3 strings, no markdown:
["question 1", "question 2", "question 3"]""")

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context", "filename"],
    template="""Summarize this document comprehensively.

DOCUMENT: {filename}
CONTENT: {context}

Structure your summary as:
1. **Overview** (2-3 sentences)
2. **Key Points** (5-7 bullet points)
3. **Main Conclusions**
4. **Important Data/Stats**
5. **Target Audience**

SUMMARY:""")

INSIGHTS_PROMPT = PromptTemplate(
    input_variables=["context", "filename"],
    template="""Extract the top 5 key insights from this document.

DOCUMENT: {filename}
CONTENT: {context}

Return ONLY a JSON array of 5 objects, no markdown:
[{{"title": "...", "detail": "2-3 sentence explanation", "importance": "high/medium/low"}}, ...]""")

# ── CHAT HISTORY HELPERS ─────────────────────────────────────────────
def get_all_histories():
    histories = []
    for f in sorted(CHAT_HISTORY_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        with open(f) as fp:
            data = json.load(fp)
        histories.append({"id": f.stem, "title": data.get("title","Untitled"), "created": data.get("created",""), "updated": data.get("updated",""), "message_count": len(data.get("messages",[]))})
    return histories

def save_history(hid, title, messages):
    path = CHAT_HISTORY_DIR / f"{hid}.json"
    existing = {"created": datetime.now().isoformat()}
    if path.exists():
        with open(path) as f: existing = json.load(f)
    existing.update({"title": title, "messages": messages, "updated": datetime.now().isoformat()})
    with open(path, "w") as f: json.dump(existing, f)

def load_history(hid):
    path = CHAT_HISTORY_DIR / f"{hid}.json"
    if not path.exists(): return None
    with open(path) as f: return json.load(f)

def delete_history_file(hid):
    path = CHAT_HISTORY_DIR / f"{hid}.json"
    if path.exists():
        path.unlink()
        return True
    return False

# ── ROUTES ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
        docs=get_uploaded_docs(),
        api_configured=GROQ_API_KEY != "YOUR_GROQ_API_KEY_HERE",
        histories=get_all_histories())

@app.route("/upload", methods=["POST"])
def upload_pdf():
    global vector_store, bm25_index, bm25_docs, all_chunks
    if "file" not in request.files: return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename): return jsonify({"error": "Invalid file. Only PDFs accepted."}), 400

    filename  = secure_filename(file.filename)
    save_path = UPLOAD_DIR / filename
    file.save(str(save_path))

    try:
        pages   = PyPDFLoader(str(save_path)).load()
        chunks  = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150, separators=["\n\n","\n",". "," ",""]).split_documents(pages)
        for c in chunks:
            c.metadata["source"] = filename
            c.metadata["page"]   = c.metadata.get("page", 0) + 1

        emb = load_embedding_model()
        if vector_store is None: vector_store = FAISS.from_documents(chunks, emb)
        else: vector_store.add_documents(chunks)
        vector_store.save_local(str(FAISS_DIR))

        bm25_docs.extend([c.page_content for c in chunks])
        all_chunks.extend(chunks)
        if BM25_AVAILABLE and bm25_docs:
            bm25_index = BM25Okapi([t.lower().split() for t in bm25_docs])

        save_metadata(chunks, filename)
        return jsonify({"success": True, "filename": filename, "chunks": len(chunks), "pages": len(pages), "message": f"Ingested '{filename}' ({len(pages)} pages → {len(chunks)} chunks)"})
    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route("/ask", methods=["POST"])
def ask():
    data       = request.get_json(silent=True) or {}
    question   = data.get("question","").strip()
    api_key    = data.get("api_key","").strip() or GROQ_API_KEY
    language   = data.get("language","English")
    doc_filter = data.get("doc_filter", None)

    if api_key == "YOUR_GROQ_API_KEY_HERE" or not api_key: return jsonify({"error": "Groq API key not configured."}), 400
    if not question: return jsonify({"error": "Question cannot be empty."}), 400
    if vector_store is None: return jsonify({"error": "No documents indexed yet."}), 400

    try:
        t0   = time.time()
        docs = hybrid_retrieve(question, k=8, doc_filter=doc_filter)
        if not docs: return jsonify({"answer": "No relevant content found.", "sources": [], "latency": round(time.time()-t0,2)})

        context = "\n\n---\n\n".join([f"[Source {i+1}: {d.metadata.get('source','?')}, Page {d.metadata.get('page','?')}]\n{d.page_content}" for i,d in enumerate(docs)])
        llm     = ChatGroq(groq_api_key=api_key, model_name=GROQ_MODEL, temperature=0.2, max_tokens=4096)
        prompt  = GROUNDED_PROMPT.format(context=context, question=question, language=language)
        answer  = (llm.invoke(prompt)).content

        # Token estimate (4 chars ≈ 1 token)
        in_tok  = len(prompt)//4
        out_tok = len(answer)//4

        seen, sources = set(), []
        for d in docs:
            src, pg = d.metadata.get("source","?"), d.metadata.get("page","?")
            key = f"{src}::p{pg}"
            if key not in seen:
                seen.add(key)
                sources.append({"document": src, "page": pg, "snippet": d.page_content[:200]+"…"})

        # Follow-up questions
        followups = []
        try:
            fq_llm = ChatGroq(groq_api_key=api_key, model_name=GROQ_MODEL, temperature=0.7, max_tokens=300)
            fq_raw = fq_llm.invoke(FOLLOWUP_PROMPT.format(question=question, answer=answer[:500])).content.strip()
            if fq_raw.startswith("```"):
                fq_raw = fq_raw.split("```")[1]
                if fq_raw.startswith("json"): fq_raw = fq_raw[4:]
            followups = json.loads(fq_raw)
            if not isinstance(followups, list): followups = []
        except Exception: pass

        return jsonify({"answer": answer, "sources": sources, "latency": round(time.time()-t0,2), "model": GROQ_MODEL, "chunks_used": len(docs), "followups": followups, "tokens": {"input": in_tok, "output": out_tok, "total": in_tok+out_tok}})
    except Exception as e:
        logger.error(f"Ask error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route("/summarize", methods=["POST"])
def summarize_doc():
    data     = request.get_json(silent=True) or {}
    filename = data.get("filename","").strip()
    api_key  = data.get("api_key","").strip() or GROQ_API_KEY
    if not filename: return jsonify({"error": "No filename provided"}), 400
    if api_key == "YOUR_GROQ_API_KEY_HERE": return jsonify({"error": "API key not set"}), 400
    if vector_store is None: return jsonify({"error": "No documents indexed."}), 400

    try:
        doc_chunks = [c for c in all_chunks if c.metadata.get("source") == filename]
        if not doc_chunks: return jsonify({"error": f"No chunks for {filename}"}), 404
        context = "\n\n---\n\n".join([c.page_content for c in doc_chunks[:30]])
        llm     = ChatGroq(groq_api_key=api_key, model_name=GROQ_MODEL, temperature=0.3, max_tokens=2000)
        summary = llm.invoke(SUMMARY_PROMPT.format(context=context, filename=filename)).content
        return jsonify({"success": True, "filename": filename, "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/insights", methods=["POST"])
def extract_insights():
    data     = request.get_json(silent=True) or {}
    filename = data.get("filename","").strip()
    api_key  = data.get("api_key","").strip() or GROQ_API_KEY
    if not filename: return jsonify({"error": "No filename provided"}), 400
    if api_key == "YOUR_GROQ_API_KEY_HERE": return jsonify({"error": "API key not set"}), 400

    try:
        doc_chunks = [c for c in all_chunks if c.metadata.get("source") == filename]
        if not doc_chunks: return jsonify({"error": f"No chunks for {filename}"}), 404
        context = "\n\n---\n\n".join([c.page_content for c in doc_chunks[:25]])
        llm     = ChatGroq(groq_api_key=api_key, model_name=GROQ_MODEL, temperature=0.4, max_tokens=1500)
        raw     = llm.invoke(INSIGHTS_PROMPT.format(context=context, filename=filename)).content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"): raw = raw[4:]
        return jsonify({"success": True, "filename": filename, "insights": json.loads(raw)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/docs", methods=["GET"])
def list_docs(): return jsonify({"documents": get_uploaded_docs()})

@app.route("/delete_doc", methods=["POST"])
def delete_doc():
    global vector_store, bm25_index, bm25_docs, all_chunks
    data     = request.get_json(silent=True) or {}
    filename = data.get("filename","").strip()
    if not filename: return jsonify({"error": "No filename provided"}), 400
    try:
        if META_FILE.exists():
            with open(META_FILE) as f: meta = json.load(f)
            meta["chunks"] = [c for c in meta["chunks"] if c["source"] != filename]
            with open(META_FILE,"w") as f: json.dump(meta, f)
        pdf = UPLOAD_DIR / filename
        if pdf.exists(): pdf.unlink()
        remaining = [c for c in all_chunks if c.metadata.get("source") != filename]
        all_chunks.clear(); all_chunks.extend(remaining)
        if remaining:
            emb = load_embedding_model()
            vector_store = FAISS.from_documents(remaining, emb)
            vector_store.save_local(str(FAISS_DIR))
            if BM25_AVAILABLE:
                texts = [c.page_content for c in remaining]
                bm25_docs.clear(); bm25_docs.extend(texts)
                bm25_index = BM25Okapi([t.lower().split() for t in texts])
        else:
            import shutil
            if FAISS_DIR.exists(): shutil.rmtree(FAISS_DIR); FAISS_DIR.mkdir(exist_ok=True)
            vector_store = None; bm25_index = None; bm25_docs.clear()
        return jsonify({"success": True, "message": f"Removed {filename}"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear", methods=["POST"])
def clear_index():
    global vector_store, bm25_index, bm25_docs, all_chunks
    import shutil
    if FAISS_DIR.exists(): shutil.rmtree(FAISS_DIR); FAISS_DIR.mkdir(exist_ok=True)
    if META_FILE.exists(): META_FILE.unlink()
    for f in UPLOAD_DIR.glob("*.pdf"): f.unlink()
    vector_store = None; bm25_index = None; bm25_docs = []; all_chunks = []
    return jsonify({"success": True, "message": "Index cleared."})

# ── HISTORY ROUTES ────────────────────────────────────────────────────
@app.route("/history", methods=["GET"])
def list_histories(): return jsonify({"histories": get_all_histories()})

@app.route("/history/save", methods=["POST"])
def save_history_route():
    data = request.get_json(silent=True) or {}
    hid  = data.get("id", hashlib.md5(str(time.time()).encode()).hexdigest()[:12])
    save_history(hid, data.get("title","Untitled Chat"), data.get("messages",[]))
    return jsonify({"success": True, "id": hid})

@app.route("/history/<hid>", methods=["GET"])
def load_history_route(hid):
    data = load_history(hid)
    return jsonify(data) if data else (jsonify({"error": "Not found"}), 404)

@app.route("/history/<hid>", methods=["DELETE"])
def delete_history_route(hid):
    return jsonify({"success": delete_history_file(hid)})

@app.route("/history/search", methods=["POST"])
def search_history():
    data  = request.get_json(silent=True) or {}
    query = data.get("query","").strip().lower()
    if not query: return jsonify({"results": []})
    results = []
    for f in CHAT_HISTORY_DIR.glob("*.json"):
        with open(f) as fp: hist = json.load(fp)
        msgs = hist.get("messages",[])
        matches = [{"role": m.get("role",""), "snippet": m["content"][:150]+"…"} for m in msgs if query in m.get("content","").lower()]
        if matches or query in hist.get("title","").lower():
            results.append({"id": f.stem, "title": hist.get("title","Untitled"), "updated": hist.get("updated",""), "matches": matches[:3]})
    return jsonify({"results": results})

# ── STARTUP ───────────────────────────────────────────────────────────
with app.app_context():
    load_embedding_model()
    load_vector_store()

if __name__ == "__main__":
    print("\n" + "═"*58)
    print("  NexusQuery v3: Enterprise RAG Intelligence")
    print("  Running at → http://localhost:5000")
    if GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        print("  ⚠  Set your Groq API key in app.py")
    print("  Features: History · Summary · Insights · Languages · More")
    print("═"*58+"\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
