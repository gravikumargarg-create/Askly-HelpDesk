"""
Askly - RAG pipeline: context-aware answer generation with source transparency.
"""
from config import GEMINI_API_KEY

try:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    _model = genai.GenerativeModel("gemini-1.5-flash") if GEMINI_API_KEY else None
except Exception:
    _model = None


def _format_context(retrieved: list[dict]) -> str:
    parts = []
    for i, r in enumerate(retrieved, 1):
        parts.append(f"[{i}] (Source: {r['source']})\n{r['content']}")
    return "\n\n".join(parts)


def _format_chat_history(messages: list[dict]) -> str:
    if not messages:
        return ""
    lines = []
    for m in messages:
        role = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {m.get('content', '')}")
    return "\n".join(lines[-10:])  # last 10 turns


def generate_answer(
    query: str,
    retrieved: list[dict],
    chat_history: list[dict] | None = None,
    add_proactive: bool = True,
) -> tuple[str, list[dict]]:
    """
    Generate answer grounded in retrieved context. Returns (answer_text, sources).
    Context-aware: uses chat_history for follow-up questions.
    """
    chat_history = chat_history or []
    context = _format_context(retrieved)
    history_str = _format_chat_history(chat_history)

    prompt = f"""You are Askly, a helpful enterprise helpdesk assistant. Answer ONLY using the provided context. If the answer is not in the context, say "I couldn't find this in the knowledge base. Please contact support or escalate to a human agent."

Context from enterprise documentation:
---
{context}
---

"""
    if history_str:
        prompt += f"Recent conversation:\n{history_str}\n\n"
    prompt += f"User: {query}\n\nAssistant:"

    if not _model:
        # Fallback when no API key
        if retrieved:
            return (
                "Here is relevant information from the knowledge base:\n\n" + context[:500] + "\n\n(Set GEMINI_API_KEY in .env for full RAG answers.)",
                retrieved,
            )
        return "I couldn't find this in the knowledge base. Please contact support.", []

    try:
        response = _model.generate_content(prompt)
        answer = (response.text or "").strip()
    except Exception:
        answer = "Sorry, I couldn't generate an answer. Please try again or contact support."

    # Proactive: suggest related help
    proactive = ""
    q = query.lower()
    if add_proactive and retrieved and ("password" in q or "reset" in q):
        proactive = " Would you also like guidance on updating your 2FA settings?"
    elif add_proactive and retrieved and ("leave" in q or "medical" in q or "sick" in q):
        proactive = " Would you also like to check your leave balance or request annual leave?"

    if proactive and proactive not in answer:
        answer = answer.rstrip(". ") + "." + proactive

    sources = [{"source": r["source"], "snippet": r["content"][:200]} for r in retrieved]
    return answer, sources
