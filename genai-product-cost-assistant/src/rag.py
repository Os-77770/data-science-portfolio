"""Document retrieval for the Product Cost Assistant.

Reads the synthetic supplier documents, splits them into chunks, embeds
each chunk with the cached all-MiniLM-L6-v2 model (ONNX, run locally with
onnxruntime), and stores the vectors in a FAISS index. Retrieval returns
the most relevant chunks with their source document, so every answer can
cite where it came from.
"""

import json
import os
import re

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE, "data", "documents")
OUT_DIR = os.path.join(BASE, "outputs")
# The embedding model is resolved by name, never by a hardcoded path,
# so the project works on any machine that clones it. Set
# EMBEDDING_MODEL_DIR to point at a local copy, or EMBEDDING_MODEL to
# name a different Hugging Face model; otherwise the model is taken
# from (or downloaded into) the local Hugging Face cache.
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
INDEX_PATH = os.path.join(OUT_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(OUT_DIR, "chunks.json")


def _resolve_embedding_model_dir():
    """Return the local directory holding the embedding model files."""
    env_dir = os.environ.get("EMBEDDING_MODEL_DIR")
    if env_dir:
        return env_dir
    from huggingface_hub import snapshot_download
    return snapshot_download(
        repo_id=EMBEDDING_MODEL,
        allow_patterns=["onnx/*", "tokenizer.json", "config.json"],
    )


def _model_paths():
    model_dir = _resolve_embedding_model_dir()
    return (os.path.join(model_dir, "onnx", "model.onnx"),
            os.path.join(model_dir, "tokenizer.json"))

CHUNK_CHARS = 500
MAX_TOKENS = 256

_tokenizer = None
_session = None


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        from tokenizers import Tokenizer
        _model_path, tokenizer_path = _model_paths()
        _tokenizer = Tokenizer.from_file(tokenizer_path)
        _tokenizer.enable_truncation(max_length=MAX_TOKENS)
        _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    return _tokenizer


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        model_path, _tokenizer_path = _model_paths()
        _session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
    return _session


def load_documents():
    """Return a list of (filename, title, text) for every document."""
    docs = []
    for name in sorted(os.listdir(DOCS_DIR)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(DOCS_DIR, name)) as f:
            text = f.read().strip()
        title = text.split("\n")[0].strip()
        docs.append((name, title, text))
    return docs


def chunk_text(text):
    """Split text into ~500-char chunks at sentence boundaries, with a
    one-sentence overlap so a fact split across a boundary is not lost."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks = []
    current = ""
    overlap = ""
    for sentence in sentences:
        candidate = (current + " " + sentence).strip() if current else sentence
        if len(candidate) > CHUNK_CHARS and current:
            chunks.append(current)
            overlap = current.split(". ")[-1] if ". " in current else current
            current = (overlap + " " + sentence).strip() if overlap else sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def build_chunks():
    """Chunk every document. Returns a list of chunk dicts."""
    chunks = []
    for filename, title, text in load_documents():
        for i, piece in enumerate(chunk_text(text)):
            chunks.append({
                "doc": filename,
                "title": title,
                "chunk_id": i,
                "text": piece,
            })
    return chunks


def embed_texts(texts, batch_size=8):
    """Embed a list of texts. Returns a float32 array, L2-normalized."""
    tok = _get_tokenizer()
    session = _get_session()
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encodings = [tok.encode(t) for t in batch]
        max_len = max(len(e.ids) for e in encodings)
        ids = np.array(
            [e.ids + [0] * (max_len - len(e.ids)) for e in encodings],
            dtype=np.int64)
        mask = np.array(
            [e.attention_mask + [0] * (max_len - len(e.attention_mask))
             for e in encodings],
            dtype=np.int64)
        type_ids = np.array(
            [e.type_ids + [0] * (max_len - len(e.type_ids))
             for e in encodings],
            dtype=np.int64)
        outputs = session.run(
            [output_name],
            {input_name: ids, "attention_mask": mask,
             "token_type_ids": type_ids})[0]
        masked = outputs * mask[:, :, None]
        summed = masked.sum(axis=1)
        counts = mask.sum(axis=1, keepdims=True).clip(min=1)
        mean_pooled = summed / counts
        norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True).clip(min=1e-9)
        vectors.append(mean_pooled / norms)
    return np.vstack(vectors).astype(np.float32)


def build_index():
    """Build the FAISS index from the documents and save it with the
    chunk metadata. Returns (chunks, index)."""
    import faiss
    os.makedirs(OUT_DIR, exist_ok=True)
    chunks = build_chunks()
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w") as f:
        json.dump(chunks, f, indent=2)
    return chunks, index


def load_index():
    """Load the saved FAISS index and chunk metadata."""
    import faiss
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH) as f:
        chunks = json.load(f)
    return chunks, index


def retrieve(query, k=3):
    """Return the top-k chunks for a query as (score, chunk) pairs."""
    chunks, index = load_index()
    query_vec = embed_texts([query])
    scores, ids = index.search(query_vec, k)
    return [(float(scores[0][i]), chunks[int(ids[0][i])])
            for i in range(k)]
