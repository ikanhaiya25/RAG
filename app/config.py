import os 
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
CHUNKS_PATH = ROOT / "data" / "chunks.json"

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
RERANK_MODEL = os.getenv("RERANK_MODEL", "rerank=v5.0-fast")

INDEX_NAME = "hybrid-rag"
NAMESPACE = "docs"

CANDIDATES = 20 
TOP_K = 5
RRF_K = 60

DEMO_API_KEY = os.getenv("DEMO_API_KEY","")