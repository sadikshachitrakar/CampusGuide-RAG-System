from campusguide.graph import build_graph, make_initial_state


def main():
    graph = build_graph()
    question = input("Ask CampusGuide: ").strip()
    result = graph.invoke(make_initial_state(question))

    print("\nAnswer:")
    print(result["answer"])
    print("\nRoute:", result["route"])
    print("Status:", result["final_status"])
    print("Iterations:", result["iteration_count"])


if __name__ == "__main__":
    main()
