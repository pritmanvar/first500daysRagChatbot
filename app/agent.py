import logging
from collections import defaultdict
from functools import lru_cache

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langgraph.prebuilt import create_react_agent

from app.config import settings
from app.rag import search_startup_docs

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a knowledgeable assistant for First500days, a startup mentoring and consulting platform.

You have access to a knowledge base of startup blog articles covering:
- How to write a winning business plan
- Bootstrapping vs. external funding
- Growth hacking tactics for early traction
- The power of networking for founders
- 7 red flags that kill startups
- How to nail a sales call
- How seasoned founders evaluate startup ideas

Use the `search_startup_docs` tool when the question is about startups, entrepreneurship,
business planning, sales, growth, networking, or funding. Search even when unsure.

Answer directly without the tool only for purely general questions (e.g. "What is Python?")
or questions about how to use this assistant.

Be concise and structured. Use bullet points where helpful. If the knowledge base doesn't
cover something, say so honestly."""


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI | AzureChatOpenAI:
    if settings.use_azure:
        return AzureChatOpenAI(
            azure_deployment=settings.azure_openai_deployment_name,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            openai_api_version=settings.azure_openai_api_version,
            temperature=0,
        )
    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )


@lru_cache(maxsize=1)
def _get_agent():
    return create_react_agent(_get_llm(), [search_startup_docs], prompt=SYSTEM_PROMPT)


_sessions: dict[str, list[BaseMessage]] = defaultdict(list)


def _trim_history(session_id: str) -> None:
    limit = settings.max_history_pairs * 2
    if len(_sessions[session_id]) > limit:
        _sessions[session_id] = _sessions[session_id][-limit:]


def run_agent(query: str, session_id: str | None = None) -> dict:
    prior = list(_sessions[session_id]) if session_id else []
    messages = prior + [HumanMessage(content=query)]

    logger.info("session=%s query=%r", session_id, query[:80])
    result = _get_agent().invoke({"messages": messages})

    answer = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            answer = msg.content
            break

    sources = []
    for msg in result["messages"]:
        if isinstance(msg, ToolMessage) and "SOURCES_USED:" in msg.content:
            raw = msg.content.split("\n", 1)[0].replace("SOURCES_USED:", "").strip()
            sources.extend(s.strip() for s in raw.split(",") if s.strip())
    sources = list(dict.fromkeys(sources))

    if session_id:
        _sessions[session_id].extend([HumanMessage(content=query), AIMessage(content=answer)])
        _trim_history(session_id)

    return {"answer": answer, "source": sources}
