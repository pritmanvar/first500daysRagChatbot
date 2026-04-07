from langchain_core.tools import tool

from app.vectorstore import retrieve


@tool
def search_startup_docs(query: str) -> str:
    """Search the First500days startup blog knowledge base for relevant information.

    Use this tool for any question about startups, entrepreneurship, business planning,
    bootstrapping, growth hacking, networking, sales calls, fundraising, or how founders
    evaluate ideas.

    Returns relevant excerpts prefixed with SOURCES_USED.
    """
    context, sources = retrieve(query)
    if not context.strip():
        return "No relevant documents found for this query."
    return f"SOURCES_USED: {', '.join(sources)}\n\n{context}"
