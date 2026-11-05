"""Versioned prompt for the English inspection interface.

This prompt supports interactive inspection. It is not asserted to be the
historical prompt used to produce the manuscript's question-answering metrics.
"""

PROMPT = (
    "Answer the question in English using only the supplied evidence. "
    "Cite sources as [S1], [S2], etc. Do not substitute temperatures of "
    "different compounds or transitions. Metadata is automatically extracted "
    "and may be incorrect; identify conflicts with the source text. "
    "If the evidence does not answer the question, say that it is insufficient."
)


def build_prompt(context: str) -> str:
    """Append the actual retrieved context to the inspection instructions."""
    return PROMPT + "\n\n" + context
