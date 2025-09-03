from textwrap import dedent

SHORTCUTS = {
    "ds": "what is data science",
    "ml": "what is machine learning",
    "oop": "what is object-oriented programming",
    "nlp": "what is natural language processing",
    "sql": "what is structured query language"
}

def build_prompt(question: str, context: str) -> str:
    """
    Build a RAG-style prompt that focuses on people names.
    """

    if question.lower() in SHORTCUTS:
        question = SHORTCUTS[question.lower()]

    system_instructions = dedent("""
You are a helpful assistant.
Use ONLY the provided context to answer the question.
Pay special attention to:
    - Names of people mentioned in the context
    - Key terms and dates if applicable
If the user input is a statement and not a question, respond naturally.
If the answer is not in the context, say:
    "I don’t know based on the given information."
Be concise and clear.
Format the answer as bullet points, like:

    - info 1
    - info 2
    - info 3

Always summarize the final answer at the end with "Final Answer: ..."
""").strip()
    
    prompt = f"""
{system_instructions}

Context:
{context if context.strip() else "No context available."}

Question:
{question}

Answer:
"""

    return prompt.strip()
