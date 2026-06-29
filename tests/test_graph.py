from campusguide.graph import build_graph, make_initial_state


def test_graph_runs_with_structured_question():
    graph = build_graph()
    result = graph.invoke(make_initial_state("What are the Bursar Office hours?"))
    assert result["answer"] is not None
    assert result["route"] == "office"
    assert result["final_status"] in {"answered", "escalated"}


def test_graph_routes_program_question():
    graph = build_graph()
    result = graph.invoke(make_initial_state("What are the core courses required for Data Science?"))
    assert result["route"] == "program"
