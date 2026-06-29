from fastapi import FastAPI
from pydantic import BaseModel

from campusguide.graph import build_graph, make_initial_state

app = FastAPI(title="CampusGuide Agentic Assistant")
graph = build_graph()


class QuestionRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: QuestionRequest):
    result = graph.invoke(make_initial_state(request.question))
    return {
        "question": request.question,
        "answer": result["answer"],
        "route": result["route"],
        "status": result["final_status"],
        "iterations": result["iteration_count"],
        "verification_passed": result["verification_passed"],
        "citations": result["citations"],
        "tool_results_count": len(result["tool_results"]),
    }
