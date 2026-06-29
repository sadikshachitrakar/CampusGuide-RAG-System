from campusguide.evaluation import evaluate_agent


def main():
    results = evaluate_agent()
    print(results)
    print("\nSaved agentic_evaluation.csv")


if __name__ == "__main__":
    main()
