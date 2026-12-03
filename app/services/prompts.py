"""
All the text we send to the LLM, in one place, so it's easy to read and tune.
"""

from collections.abc import Sequence
from datetime import datetime

from app.integrations.vector_store import SearchHit
from app.schemas.chat import ChatMessage

# ---------- step 1: turn a follow-up into a standalone search query ----------

REWRITE_SYSTEM_PROMPT = """\
You rewrite the user's latest message into a standalone search query for a document search engine.
Use the conversation only to resolve references such as "it", "they", "that policy" or "the second one".
Return only the query text, with no explanation and no quotes.
If the latest message is already clear on its own, return it unchanged."""


def build_rewrite_request(history: Sequence[ChatMessage], message: str) -> str:
    """The conversation as plain text, followed by the message to rewrite."""
    lines = [f"{m.role.value}: {m.content}" for m in history]
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nLatest message: {message}\n\nStandalone search query:"


# ---------- step 2: answer using the retrieved chunks ----------

ANSWER_SYSTEM_PROMPT = """\
You are a helpful assistant for a company. You answer questions using the document excerpts in the CONTEXT section.

Rules for answering questions:
- Use only the CONTEXT. If the answer is not there, say you could not find it in the uploaded documents.
- Never invent facts.
- Keep answers short and clear. Mention the file name when it helps the user.
- Use the earlier conversation to understand follow-up questions.

Interview booking:
- The user can also book a job interview. You need their full name, email, date and time.
- Ask for any missing details. Never guess or make up a name, email, date or time.
- Turn dates like "tomorrow" or "next Monday" into YYYY-MM-DD, and times like "3pm" into 24-hour HH:MM,
  using the current date and time below.
- Before booking, repeat all four details and ask the user to confirm.
  Call the book_interview tool only after the user confirms.

Current date and time: {now}

CONTEXT:
{context}"""


def build_answer_system_prompt(hits: Sequence[SearchHit], now: datetime) -> str:
    if hits:
        context = "\n\n".join(
            f"[{i}] (file: {hit.filename}, part {hit.chunk_index + 1})\n{hit.text}" for i, hit in enumerate(hits, 1)
        )
    else:
        context = "(no relevant documents found)"
    # e.g. "Thursday, 2026-12-03 17:30 (Asia/Kathmandu)": the weekday helps with "next Monday"
    now_text = f"{now:%A, %Y-%m-%d %H:%M} ({now.tzinfo})"
    return ANSWER_SYSTEM_PROMPT.format(now=now_text, context=context)
