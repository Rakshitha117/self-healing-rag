
import ollama


MODEL_NAME = "llama3.2"


def _ask(prompt):
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return response["message"]["content"].strip()


def keywords(question):
    result = _ask(
        "Extract 4 to 6 important search terms from this question. "
        "Return only the terms, without explanation:\n" + question
    )
    return [result] if result else [question]


def hyde(question):
    result = _ask(
        "Write a short hypothetical policy passage that could answer this question. "
        "Do not add explanations outside the passage:\n" + question
    )
    return [result] if result else [question]


def decompose(question):
    result = _ask(
        "Break this question into 1 to 3 simple, specific search questions. "
        "Return one question per line, without numbering:\n" + question
    )
    queries = [line.strip("- \t") for line in result.splitlines() if line.strip()]
    return queries[:3] or [question]


def step_back(question):
    result = _ask(
        "Rewrite this as a broader question about the underlying policy topic. "
        "Return only the question:\n" + question
    )
    return [result] if result else [question]


def strategies_for(verdict):
    if verdict == "AMBIGUOUS":
        return [("decompose", decompose), ("step_back", step_back),
                ("keywords", keywords)]
    return [("keywords", keywords), ("hyde", hyde),
            ("decompose", decompose)]
