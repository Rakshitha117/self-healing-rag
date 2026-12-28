"""Enterprise LLM generation module powered by LangChain and local Ollama.

Provides structured prompt templates, deterministic temperature configuration,
token streaming, and LCEL chain composition while preserving full backward
compatibility with the existing Self-Healing RAG pipeline.
"""

from typing import Iterator, Optional
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

MODEL_NAME = "llama3.2"

SYSTEM_PROMPT = """You are an enterprise knowledge assistant.

Answer the question using ONLY the information provided in the context.

STRICT OPERATIONAL RULES:
- If the answer exists in the context, give the answer directly, clearly, and concisely.
- Do not state that information is missing when the answer is present in the context.
- Do not use outside knowledge or extrapolate beyond the provided text.
- Do not invent facts, numbers, dates, or policy conditions.
- Base your statements strictly on the verified facts."""

HUMAN_PROMPT_TEMPLATE = """CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


def get_llm(model_name: str = MODEL_NAME, temperature: float = 0.0) -> ChatOllama:
    """Return a configured ChatOllama instance."""
    return ChatOllama(
        model=model_name,
        temperature=temperature,
    )


def get_generation_prompt() -> ChatPromptTemplate:
    """Construct the standardized ChatPromptTemplate for grounded QA."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT_TEMPLATE),
        ]
    )


def get_generation_chain(
    model_name: str = MODEL_NAME,
    temperature: float = 0.0,
):
    """Compose the LangChain Expression Language (LCEL) generation chain.

    Pipeline:
        ChatPromptTemplate | ChatOllama | StrOutputParser
    """
    llm = get_llm(model_name=model_name, temperature=temperature)
    prompt = get_generation_prompt()
    chain = prompt | llm | StrOutputParser()
    return chain


def generate_answer(
    question: str,
    context: str,
    model_name: str = MODEL_NAME,
) -> str:
    """Generate a grounded answer using only the retrieved context via LCEL.

    Args:
        question: The user inquiry.
        context: Extracted and verified evidence facts.
        model_name: Local model identifier (defaults to llama3.2).

    Returns:
        The generated answer string.
    """
    chain = get_generation_chain(model_name=model_name)
    response = chain.invoke(
        {
            "context": context,
            "question": question,
        }
    )
    return response.strip()


def generate_answer_stream(
    question: str,
    context: str,
    model_name: str = MODEL_NAME,
) -> Iterator[str]:
    """Stream token chunks for real-time user-facing generation.

    Args:
        question: The user inquiry.
        context: Extracted and verified evidence facts.
        model_name: Local model identifier (defaults to llama3.2).

    Yields:
        Incremental string chunks.
    """
    chain = get_generation_chain(model_name=model_name)
    for chunk in chain.stream(
        {
            "context": context,
            "question": question,
        }
    ):
        yield chunk
