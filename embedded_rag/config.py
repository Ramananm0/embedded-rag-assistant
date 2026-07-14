import os
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]
DB_DIR = APP_ROOT / "rag_db"
VECTOR_STORE_PATH = DB_DIR / "vectors.json"
DEFAULT_COLLECTION = "embedded_knowledge"

DEFAULT_LLM_MODEL = os.environ.get("EMBEDDED_RAG_LLM", "qwen2.5-coder:7b")
DEFAULT_EMBED_MODEL = os.environ.get("EMBEDDED_RAG_EMBED", "nomic-embed-text")

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".py",
    ".ini",
    ".ioc",
    ".ld",
    ".s",
    ".asm",
    ".log",
    ".json",
    ".yaml",
    ".yml",
}

TEXT_EXTENSIONS = SUPPORTED_EXTENSIONS - {".pdf"}
