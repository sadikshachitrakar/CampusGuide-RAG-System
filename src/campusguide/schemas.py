from typing import Literal, TypedDict

Route = Literal["rag", "office", "deadline", "calculation", "program", "unknown"]
Status = Literal["answered", "escalated", "failed"]


class AgentState(TypedDict):
    question: str
    route: Route
    rewritten_question: str | None
    tool_results: list[str]
    context_sufficient: bool
    answer: str | None
    citations: list[str]
    verification_passed: bool
    iteration_count: int
    final_status: Status | None
