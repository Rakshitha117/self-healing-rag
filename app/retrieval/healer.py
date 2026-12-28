"""Self-Healing Query Reformulation Strategies using LangChain LCEL chains.

Transforms ambiguous, failing, or under-specified queries into high-recall
search targets using four distinct reformulation strategies:
1. Keyword Extraction (Sparse/Lexical focus)
2. Hypothetical Document Embeddings - HyDE (Dense Semantic focus)
3. Query Decomposition (Multi-hop policy queries)
4. Step-Back Prompting (Broad conceptual exploration)
"""

from typing import Callable, List, Tuple
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

MODEL_NAME = "llama3.2"


def _get_llm(temperature: float = 0.0) -> ChatOllama:
    """Return configured ChatOllama instance for query reformulation."""
    return ChatOllama(
        model=MODEL_NAME,
        temperature=temperature,
    )


# -----------------------------------------------------------------------------
# 1. Keyword Extraction Chain
# -----------------------------------------------------------------------------
KEYWORDS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert search engineer. Extract 4 to 6 essential, specific "
            "search keywords and terms from the user query. Output only the terms separated by spaces or commas, without explanations.",
        ),
        ("human", "{question}"),
    ]
)


def get_keywords_chain():
    """Build LCEL chain for keyword extraction."""
    return KEYWORDS_PROMPT | _get_llm(temperature=0.0) | StrOutputParser()


def keywords(question: str) -> List[str]:
    """Extract essential search keywords via LCEL chain."""
    try:
        chain = get_keywords_chain()
        result = chain.invoke({"question": question}).strip()
        return [result] if result else [question]
    except Exception:
        return [question]


# -----------------------------------------------------------------------------
# 2. Hypothetical Document Embeddings (HyDE) Chain
# -----------------------------------------------------------------------------
HYDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an enterprise document author. Write a short, hypothetical 1-2 sentence "
            "policy passage that directly and authoritatively answers the user query. "
            "Output only the passage text without commentary or preamble.",
        ),
        ("human", "{question}"),
    ]
)


def get_hyde_chain():
    """Build LCEL chain for HyDE passage synthesis."""
    return HYDE_PROMPT | _get_llm(temperature=0.1) | StrOutputParser()


def hyde(question: str) -> List[str]:
    """Generate a hypothetical policy excerpt for dense vector matching."""
    try:
        chain = get_hyde_chain()
        result = chain.invoke({"question": question}).strip()
        return [result] if result else [question]
    except Exception:
        return [question]


# -----------------------------------------------------------------------------
# 3. Query Decomposition Chain
# -----------------------------------------------------------------------------
DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Break down the user's inquiry into 1 to 3 distinct, atomic, and specific search sub-questions. "
            "Output one question per line without numbering, bullets, or commentary.",
        ),
        ("human", "{question}"),
    ]
)


def get_decompose_chain():
    """Build LCEL chain for query decomposition."""
    return DECOMPOSE_PROMPT | _get_llm(temperature=0.0) | StrOutputParser()


def decompose(question: str) -> List[str]:
    """Break a multi-aspect query into atomic search questions."""
    try:
        chain = get_decompose_chain()
        result = chain.invoke({"question": question}).strip()
        queries = [
            line.strip("- \t•*")
            for line in result.splitlines()
            if line.strip()
        ]
        return queries[:3] or [question]
    except Exception:
        return [question]


# -----------------------------------------------------------------------------
# 4. Step-Back Prompting Chain
# -----------------------------------------------------------------------------
STEP_BACK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a knowledge retrieval assistant. Take the user's specific query and formulate "
            "a broader, step-back question covering the high-level policy or foundational topic. "
            "Output only the single question without commentary.",
        ),
        ("human", "{question}"),
    ]
)


def get_step_back_chain():
    """Build LCEL chain for step-back reformulation."""
    return STEP_BACK_PROMPT | _get_llm(temperature=0.0) | StrOutputParser()


def step_back(question: str) -> List[str]:
    """Generate a broader step-back question for higher conceptual recall."""
    try:
        chain = get_step_back_chain()
        result = chain.invoke({"question": question}).strip()
        return [result] if result else [question]
    except Exception:
        return [question]


# -----------------------------------------------------------------------------
# Strategy Router
# -----------------------------------------------------------------------------
def strategies_for(
    verdict: str,
) -> List[Tuple[str, Callable[[str], List[str]]]]:
    """Return ordered healing strategies appropriate for the grading verdict."""
    if verdict == "AMBIGUOUS":
        return [
            ("decompose", decompose),
            ("step_back", step_back),
            ("keywords", keywords),
        ]
    return [
        ("keywords", keywords),
        ("hyde", hyde),
        ("decompose", decompose),
    ]
