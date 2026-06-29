from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from campusguide.llm import call_llm
from campusguide.prompts import ANSWER_PROMPT
from campusguide.schemas import AgentState
from campusguide.tools import (
    calculate_days_until_raw,
    extract_first_date,
    lookup_deadline_raw,
    lookup_office_raw,
    lookup_program_raw,
    search_campus_docs_raw,
)


def make_initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "route": "unknown",
        "rewritten_question": None,
        "tool_results": [],
        "context_sufficient": False,
        "answer": None,
        "citations": [],
        "verification_passed": False,
        "iteration_count": 0,
        "final_status": None,
    }


def route_question(state: AgentState) -> AgentState:
    q = state["question"].lower()

    if any(term in q for term in ["days until", "how many days", "time until"]):
        route = "calculation"
    elif any(term in q for term in ["office", "hours", "contact", "email", "phone", "location"]):
        route = "office"
    elif any(term in q for term in ["deadline", "due", "add/drop", "registration", "payment"]):
        route = "deadline"
    elif any(term in q for term in ["program", "core course", "courses", "requirement", "elective"]):
        route = "program"
    else:
        route = "rag"

    return {**state, "route": route}


def call_tool(state: AgentState) -> AgentState:
    question = state.get("rewritten_question") or state["question"]
    route = state["route"]

    if route == "office":
        result = lookup_office_raw(question)
    elif route == "deadline":
        result = lookup_deadline_raw(question)
    elif route == "calculation":
        deadline_result = lookup_deadline_raw(question)
        date_value = extract_first_date(deadline_result)
        if date_value:
            calculation = calculate_days_until_raw(date_value)
            result = f"{deadline_result}\n\nCalculation: {calculation}"
        else:
            result = deadline_result
    elif route == "program":
        structured = lookup_program_raw(question)
        if structured.startswith("No matching"):
            result = search_campus_docs_raw(question)
        else:
            result = structured
    else:
        result = search_campus_docs_raw(question)

    return {**state, "tool_results": state.get("tool_results", []) + [result]}


def grade_context(state: AgentState) -> AgentState:
    latest = state["tool_results"][-1] if state["tool_results"] else ""
    weak_markers = [
        "No relevant campus documents found",
        "No matching office found",
        "No matching deadline found",
        "No matching program information found",
    ]
    sufficient = bool(latest.strip()) and not any(marker in latest for marker in weak_markers)
    return {**state, "context_sufficient": sufficient}


def rewrite_question(state: AgentState) -> AgentState:
    question = state["question"]
    rewritten = (
        f"University of New Haven {question} academic catalog syllabus policy "
        "program requirement office deadline"
    )
    return {
        **state,
        "rewritten_question": rewritten,
        "iteration_count": state["iteration_count"] + 1,
    }


def generate_answer(state: AgentState) -> AgentState:
    context = "\n\n".join(state["tool_results"])
    prompt = ANSWER_PROMPT.format(question=state["question"], context=context)
    answer = call_llm(prompt)

    citations = []
    for line in context.splitlines():
        if line.startswith("[Doc "):
            citations.append(line.strip())

    return {**state, "answer": answer, "citations": citations}


def verify_answer(state: AgentState) -> AgentState:
    answer = state.get("answer") or ""
    context = "\n\n".join(state.get("tool_results", []))

    weak_answer = "could not confirm" in answer.lower() or "not enough" in answer.lower()
    has_context = len(context.strip()) >= 40
    passed = has_context and state["context_sufficient"] and not weak_answer

    return {**state, "verification_passed": passed}


def final_or_escalate(state: AgentState) -> AgentState:
    if state["verification_passed"]:
        return {**state, "final_status": "answered"}

    fallback = (
        "I could not confirm the answer from the available campus sources. "
        "Please check the official university website or contact the relevant office."
    )
    return {**state, "answer": fallback, "final_status": "escalated"}


def next_after_grading(state: AgentState) -> str:
    if state["context_sufficient"]:
        return "generate_answer"
    if state["iteration_count"] < 2:
        return "rewrite_question"
    return "final_or_escalate"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("route_question", route_question)
    graph.add_node("call_tool", call_tool)
    graph.add_node("grade_context", grade_context)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("verify_answer", verify_answer)
    graph.add_node("final_or_escalate", final_or_escalate)

    graph.add_edge(START, "route_question")
    graph.add_edge("route_question", "call_tool")
    graph.add_edge("call_tool", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        next_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_question": "rewrite_question",
            "final_or_escalate": "final_or_escalate",
        },
    )
    graph.add_edge("rewrite_question", "call_tool")
    graph.add_edge("generate_answer", "verify_answer")
    graph.add_edge("verify_answer", "final_or_escalate")
    graph.add_edge("final_or_escalate", END)

    return graph.compile()
