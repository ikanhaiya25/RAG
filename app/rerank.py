import logging

from langchain_core.documents import Document

from app.clients import reranker
from app.config import TOP_K

def rerank(query:str, docs:list[Document]) -> list[Document]:
  if not docs:
    return[]
  try:
    return list(reranker().compress_documents(docs,query))
  except Exception:
    logging.exception("rerank failed, using fused order")
    return docs[:TOP_K]