from app.retrieval.query_rewriter import rewrite_query

question = "What is the maternity leave policy?"

rewritten = rewrite_query(question)

print("Original:")
print(question)

print("\nRewritten:")
print(rewritten)