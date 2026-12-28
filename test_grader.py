from app.retrieval.grader import grade_relevance


question = "What is the maternity leave policy?"

context = """
Hotel expenses are limited to INR 4000 per night.
Employees must upload original receipts with every claim.
"""

print(grade_relevance(question, context))