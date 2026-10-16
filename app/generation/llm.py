import ollama


MODEL_NAME = "llama3.2"


def generate_answer(question, context):
    """
    Generate a grounded answer using only the retrieved context.
    """

    prompt = f"""
You are an enterprise knowledge assistant.

Answer the question using ONLY the information in the context.

IMPORTANT:
- If the answer exists in the context, give the answer directly.
- Do not say that information is missing when the answer is present.
- Do not use outside knowledge.
- Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={
            "temperature": 0,
        },
    )

    return response["message"]["content"].strip()