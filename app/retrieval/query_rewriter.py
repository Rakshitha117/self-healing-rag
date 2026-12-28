import ollama


MODEL_NAME = "llama3.2"


def rewrite_query(question):
    """
    Rewrite a user question into a clearer semantic retrieval query.

    The rewritten query preserves the original intent without
    introducing unsupported facts.
    """

    prompt = f"""
You are a query rewriting component in an enterprise RAG system.

Rewrite the user's question into a clearer, more explicit
natural-language question for semantic document retrieval.

STRICT RULES:
- Preserve the exact intent of the original question.
- Preserve the original meaning.
- Make the query slightly more explicit if useful for retrieval.
- Do not invent facts.
- Do not invent numbers.
- Do not invent dates.
- Do not invent countries or locations.
- Do not invent company names.
- Do not invent policies, benefits, eligibility rules, or restrictions.
- Do not add examples.
- Do not answer the question.
- Do not convert the question into keywords.
- Return ONLY the rewritten question.
- Do not use quotation marks.

Examples:

Original:
How many days do employees have to submit expense claims?

Good rewrite:
What is the required deadline for employees to submit their expense claims?

Original:
What is the maternity leave policy?

Good rewrite:
What are the rules and requirements for the company's maternity leave policy?

Original:
How much can employees claim for meals?

Good rewrite:
What is the allowed meal expense reimbursement amount for employees?

Original:
{question}

Rewritten question:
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