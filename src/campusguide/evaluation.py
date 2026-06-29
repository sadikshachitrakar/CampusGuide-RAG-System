from pathlib import Path

import pandas as pd

from campusguide.graph import build_graph, make_initial_state


def evaluate_agent(
    dataset_path: str | Path = "data/eval/qa_dataset.csv",
    output_path: str | Path = "agentic_evaluation.csv",
) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    graph = build_graph()
    records = []

    for _, row in df.iterrows():
        question = row["question"]
        result = graph.invoke(make_initial_state(question))

        records.append(
            {
                "question": question,
                "ground_truth": row.get("ground_truth", ""),
                "expected_route": row.get("expected_route", ""),
                "actual_route": result["route"],
                "answer": result["answer"],
                "status": result["final_status"],
                "iterations": result["iteration_count"],
                "verification_passed": result["verification_passed"],
                "route_match": row.get("expected_route", "") == result["route"],
            }
        )

    output = pd.DataFrame(records)
    output.to_csv(output_path, index=False)
    return output
