import os
import re
import json
import glob
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import fitz  # PyMuPDF
from tqdm import tqdm

import faiss
from sentence_transformers import SentenceTransformer

@dataclass(frozen=True)
class RagSettings:
    embedding_model: str

    # Chunking
    chunk_tokens: int = 450
    overlap_tokens: int = 80

    # Retrieval
    initial_retrieve_k: int = 120
    final_context_chunks: int = 12

    # Company-aware selection
    per_company_soft_cap: int = 1
    allow_extra_if_margin: float = 0.04
    allow_extra_if_ratio: float = 1.08


@dataclass
class RetrievedChunk:
    chunk_id: str
    score: float
    text: str
    company: str
    filename: str
    section: str
    page_start: int
    page_end: int


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    company: str
    filename: str
    section: str
    page_start: int
    page_end: int


SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about automotive sustainability reports.\n"
    "Use ONLY the provided sources to answer.\n"
    "If the sources do not contain the answer, say so explicitly.\n"
    "Always cite sources as: [Company | Filename | Section | Pages].\n"
    "Be concise and factual.\n"
)

def format_sources(chunks: List[RetrievedChunk]) -> str:
    parts = []
    for ch in chunks:
        header = f"[{ch.company} | {ch.filename} | {ch.section} | Pages {ch.page_start}-{ch.page_end}]"
        parts.append(f"{header}\n{ch.text}")
    return "\n\n---\n\n".join(parts)

def build_user_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    sources = format_sources(chunks)
    return f"""SOURCES:
{sources}

QUESTION:
{question}

INSTRUCTIONS:
- Answer using the SOURCES only.
- If multiple companies are relevant, synthesize across them.
- Provide citations inline using the bracketed source headers.
"""

class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

def infer_company_from_filename(filename: str) -> str:
    base = os.path.basename(filename)
    name = os.path.splitext(base)[0]
    for sep in ["__", "_", "-", " "]:
        if sep in name:
            return name.split(sep)[0].strip().upper()
    return name.strip().upper()

def approx_token_count(text: str) -> int:
    # simple token proxy (fast)
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))

def extract_lines_with_style(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract line-like text with simple style signals:
      - page
      - text
      - avg_size
      - is_bold
      - is_upper
    """
    doc = fitz.open(pdf_path)
    out: List[Dict[str, Any]] = []

    for pi in range(len(doc)):
        page = doc.load_page(pi)
        d = page.get_text("dict")
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                texts = [s.get("text", "").strip() for s in spans if s.get("text", "").strip()]
                if not texts:
                    continue
                text = " ".join(texts).strip()
                if not text:
                    continue

                sizes = [float(s.get("size", 0.0)) for s in spans if s.get("size")]
                avg_size = float(np.mean(sizes)) if sizes else 0.0

                fonts = [str(s.get("font", "")) for s in spans]
                is_bold = any("Bold" in f or "bold" in f for f in fonts)

                letters = re.sub(r"[^A-Za-z]+", "", text)
                is_upper = (letters.isupper() and len(letters) >= 8)

                out.append({
                    "page": pi + 1,
                    "text": text,
                    "avg_size": avg_size,
                    "is_bold": is_bold,
                    "is_upper": is_upper,
                })

    doc.close()
    return out

def detect_heading_threshold(lines: List[Dict[str, Any]]) -> float:
    sizes = [x["avg_size"] for x in lines if x["avg_size"] > 0.0]
    if not sizes:
        return 999.0
    p75 = float(np.percentile(sizes, 75))
    p90 = float(np.percentile(sizes, 90))
    return (p75 + p90) / 2.0

def is_heading_line(item: Dict[str, Any], size_threshold: float) -> bool:
    text = item["text"].strip()
    if len(text) < 6:
        return False
    if re.fullmatch(r"\d{1,4}", text):
        return False
    if len(text) > 140:
        return False

    large = item["avg_size"] >= size_threshold and item["avg_size"] > 0
    boldish = item["is_bold"]
    upper = item["is_upper"]
    numbered = bool(re.match(r"^\s*\d+(\.\d+)*\s+\S+", text))

    score = 0
    score += 1 if large else 0
    score += 1 if boldish else 0
    score += 1 if upper else 0
    score += 1 if numbered else 0

    return score >= 2 or (numbered and (boldish or large)) or (upper and large)

def build_chunks_from_pdf(pdf_path: str, settings: RagSettings) -> List[ChunkRecord]:
    filename = os.path.basename(pdf_path)
    company = infer_company_from_filename(filename)

    items = extract_lines_with_style(pdf_path)
    if not items:
        return []

    thr = detect_heading_threshold(items)
    current_section = "UNKNOWN SECTION"

    chunks: List[ChunkRecord] = []
    buf: List[str] = []
    buf_tokens = 0
    page_start: Optional[int] = None
    page_end: Optional[int] = None

    def flush(final: bool):
        nonlocal buf, buf_tokens, page_start, page_end
        if not buf:
            return
        text = "\n".join(buf).strip()
        if not text:
            return

        idx = len(chunks)
        cid = f"{company}::{filename}::{page_start}-{page_end}::{idx}"
        chunks.append(ChunkRecord(
            chunk_id=cid,
            text=text,
            company=company,
            filename=filename,
            section=current_section,
            page_start=page_start or 1,
            page_end=page_end or (page_start or 1),
        ))

        if not final and settings.overlap_tokens > 0:
            kept: List[str] = []
            t = 0
            for ln in reversed(buf):
                t += approx_token_count(ln)
                kept.append(ln)
                if t >= settings.overlap_tokens:
                    break
            kept.reverse()
            buf = kept
            buf_tokens = sum(approx_token_count(x) for x in buf)
            page_start = None
            page_end = None
        else:
            buf = []
            buf_tokens = 0
            page_start = None
            page_end = None

    for it in items:
        if is_heading_line(it, thr):
            current_section = it["text"].strip()
            continue

        if page_start is None:
            page_start = int(it["page"])
        page_end = int(it["page"])

        line = it["text"]
        buf.append(line)
        buf_tokens += approx_token_count(line)

        if buf_tokens >= settings.chunk_tokens:
            flush(final=False)

    flush(final=True)
    return chunks

def save_state(state_path: str, settings: RagSettings, extra: Dict[str, Any]) -> None:
    data = {
        "settings": asdict(settings),
        "extra": extra,
    }
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_state(state_path: str) -> RagSettings:
    with open(state_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    s = data["settings"]
    return RagSettings(**s)

def save_chunks_jsonl(path: str, chunks: List[ChunkRecord]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

def load_chunks_jsonl(path: str) -> List[ChunkRecord]:
    chunks: List[ChunkRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                chunks.append(ChunkRecord(**d))
    return chunks

def company_aware_select(hits: List[Tuple[int, float]], chunk_records: List[ChunkRecord], settings: RagSettings) -> List[RetrievedChunk]:
    """
    hits: list of (index_in_chunk_records, score)
    """
    # sort desc by score
    hits_sorted = sorted(hits, key=lambda x: x[1], reverse=True)

    def to_rc(ix: int, score: float) -> RetrievedChunk:
        c = chunk_records[ix]
        return RetrievedChunk(
            chunk_id=c.chunk_id,
            score=float(score),
            text=c.text,
            company=c.company,
            filename=c.filename,
            section=c.section,
            page_start=c.page_start,
            page_end=c.page_end,
        )

    selected: List[RetrievedChunk] = []
    counts: Dict[str, int] = {}

    # Pass 1: diversity
    for ix, sc in hits_sorted:
        rc = to_rc(ix, sc)
        c = rc.company
        if counts.get(c, 0) < settings.per_company_soft_cap:
            selected.append(rc)
            counts[c] = counts.get(c, 0) + 1
            if len(selected) >= settings.final_context_chunks:
                return selected

    # Pass 2: allow extras only if significantly better than best-other
    selected_ids = {x.chunk_id for x in selected}
    remaining = [(ix, sc) for (ix, sc) in hits_sorted if chunk_records[ix].chunk_id not in selected_ids]

    while len(selected) < settings.final_context_chunks and remaining:
        # best remaining per company
        best_per_company: Dict[str, float] = {}
        for ix, sc in remaining:
            comp = chunk_records[ix].company
            best_per_company[comp] = max(best_per_company.get(comp, -1e9), float(sc))

        ix, sc = remaining.pop(0)
        cand = to_rc(ix, sc)
        c = cand.company

        under_cap = counts.get(c, 0) < settings.per_company_soft_cap

        best_other = -1e9
        for comp, scc in best_per_company.items():
            if comp != c:
                best_other = max(best_other, scc)

        if best_other < -1e8:
            selected.append(cand)
            counts[c] = counts.get(c, 0) + 1
            continue

        ok_margin = cand.score >= (best_other + settings.allow_extra_if_margin)
        ok_ratio = cand.score >= (best_other * settings.allow_extra_if_ratio)

        if under_cap or ok_margin or ok_ratio:
            selected.append(cand)
            counts[c] = counts.get(c, 0) + 1

    return selected

class RagEngineFaiss:
    def __init__(self, settings: RagSettings):
        self.settings = settings
        self.embedder = Embedder(settings.embedding_model)

        self.index: Optional[faiss.Index] = None
        self.chunks: List[ChunkRecord] = []

    def train_from_folder(self, docs_folder: str) -> Dict[str, int]:
        pdfs = sorted(glob.glob(os.path.join(docs_folder, "*.pdf")))
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found in: {docs_folder}")

        all_chunks: List[ChunkRecord] = []
        for pdf in tqdm(pdfs, desc="Chunking PDFs"):
            all_chunks.extend(build_chunks_from_pdf(pdf, self.settings))

        if not all_chunks:
            raise ValueError("No chunks created. Check PDF parsing.")

        texts = [c.text for c in all_chunks]
        vecs = self.embedder.encode(texts)  # normalized embeddings
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)

        dim = int(vecs.shape[1])
        # Because vectors are normalized, inner product == cosine similarity.
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)

        self.index = index
        self.chunks = all_chunks

        return {"documents": len(pdfs), "chunks": len(all_chunks), "dim": dim}

    def save(self, state_path: str, index_path: str, chunks_path: str, extra: Dict[str, Any]) -> None:
        if self.index is None or not self.chunks:
            raise RuntimeError("Nothing to save. Train first.")
        save_state(state_path, self.settings, extra)
        faiss.write_index(self.index, index_path)
        save_chunks_jsonl(chunks_path, self.chunks)

    @staticmethod
    def load(state_path: str, index_path: str, chunks_path: str) -> "RagEngineFaiss":
        settings = load_state(state_path)
        eng = RagEngineFaiss(settings)
        eng.index = faiss.read_index(index_path)
        eng.chunks = load_chunks_jsonl(chunks_path)
        return eng

    def retrieve(self, question: str) -> List[RetrievedChunk]:
        if self.index is None or not self.chunks:
            raise RuntimeError("RAG not loaded/trained.")

        qv = self.embedder.encode([question])
        qv = np.ascontiguousarray(qv, dtype=np.float32)

        k = min(self.settings.initial_retrieve_k, len(self.chunks))
        scores, idxs = self.index.search(qv, k)  # scores shape (1,k), idxs shape (1,k)

        hits: List[Tuple[int, float]] = []
        for i in range(k):
            ix = int(idxs[0, i])
            sc = float(scores[0, i])
            if ix < 0:
                continue
            hits.append((ix, sc))

        return company_aware_select(hits, self.chunks, self.settings)
