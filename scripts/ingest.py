import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.vectorstore import get_embeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BLOGS_DIR = Path(__file__).parent.parent / "data" / "blogs"
OUTPUT_PATH = Path(settings.vectorstore_path)


def ingest() -> None:
    pdf_files = sorted(BLOGS_DIR.glob("*.pdf"))
    if not pdf_files:
        logger.error("No PDF files found in %s", BLOGS_DIR)
        sys.exit(1)

    logger.info("Found %d PDF(s) in %s", len(pdf_files), BLOGS_DIR)
    all_docs = []

    for pdf_path in pdf_files:
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = pdf_path.stem
        all_docs.extend(pages)
        logger.info("  Loaded: %s (%d page(s))", pdf_path.name, len(pages))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    logger.info("Total chunks: %d", len(chunks))

    logger.info("Creating embeddings...")
    vectorstore = FAISS.from_documents(chunks, get_embeddings())

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(OUTPUT_PATH))
    logger.info("FAISS index saved to: %s — %d chunks indexed", OUTPUT_PATH, len(chunks))


if __name__ == "__main__":
    ingest()
