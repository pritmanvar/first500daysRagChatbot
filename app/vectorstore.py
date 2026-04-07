import logging
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings | AzureOpenAIEmbeddings:
    if settings.use_azure:
        return AzureOpenAIEmbeddings(
            azure_deployment=settings.azure_openai_embedding_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            openai_api_version=settings.azure_openai_api_version,
        )
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )


@lru_cache(maxsize=1)
def load_vectorstore() -> FAISS:
    logger.info("Loading FAISS index from %s", settings.vectorstore_path)
    vs = FAISS.load_local(
        settings.vectorstore_path,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    logger.info("FAISS index loaded")
    return vs


def retrieve(query: str) -> tuple[str, list[str]]:
    docs = load_vectorstore().similarity_search(query, k=settings.retrieval_k)
    sources = list({doc.metadata.get("source", "unknown") for doc in docs})
    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )
    return context, sources
