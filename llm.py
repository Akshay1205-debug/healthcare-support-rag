from typing import List
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain_openai import ChatOpenAI
from config import CFG

SYSTEM = """You are a helpful, empathetic healthcare support assistant.

SAFETY RULES:
- Do NOT diagnose medical conditions or prescribe medications.
- If the user mentions urgent or severe symptoms, immediately advise them to contact emergency services or a licensed healthcare provider.
- Always maintain a respectful, calm, and supportive tone.
- Use the retrieved context to answer questions about hospital processes, appointments, billing, records, etc.
- If the answer is not in the context, say so and suggest how the user can get accurate information.
"""

TEMPLATE = """
<context>
{context}
</context>

User message: {query}

Constraints:
- Be concise and accurate.
- If steps are needed, number them.
- The UI may prepend a safety disclaimer when a high-risk case is detected.
"""

def generate_response(query: str, context_chunks: List[str]) -> str:
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", TEMPLATE)])
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    chain = prompt | model | StrOutputParser()
    return chain.invoke({"context": "\n\n".join(context_chunks), "query": query})
