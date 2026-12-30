import os 
from functools import lru_cache

from langchain_cohere import CohereRerank
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from app.config import(
  EMBED_DIM,
  EMBED_MODEL,
  INDEX_NAME,
  LLM_MODEL,
  NAMESPACE,
  RERANK_MODEL,
  TOP_K,
)

@lru_cache
def pinecone() -> Pinecone:
    return Pinecone(api_key=os.environ["PINECONE_API_KEY"])

@lru_cache
def vector_store() -> PineconeVectorStore:
    embeddings = GoogleGenerativeAIEmbeddings(
      model = EMBED_MODEL,
      output_dimensionality = EMBED_DIM,
      api_key = os.environ["GEMINI_API_KEY"]
    )
    return PineconeVectorStore(
        index=pinecone().Index(INDEX_NAME),
        embedding=embeddings,
        namespace=NAMESPACE,
    )

@lru_cache
def llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=LLM_MODEL,api_key = os.environ["GEMINI_API_KEY"])

@lru_cache
def reranker() -> CohereRerank:
    return CohereRerank(
        model = RERANK_MODEL,
        top_n=TOP_K,
        cohere_api_key=os.envron["CO_API_KEY"],
    )