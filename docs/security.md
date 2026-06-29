# Reliability and safety notes

The assistant is designed for read-only campus information workflows.

## Controls

- Tools only read from local documents and structured CSV files.
- There is no unrestricted SQL execution.
- The graph checks whether tool results are strong enough before answering.
- The graph retries weak retrieval with a rewritten query.
- The final step returns a fallback when evidence is insufficient.
- Time-sensitive details should be verified with official university offices.

## Recommended production improvements

- Replace sample structured data with verified official sources.
- Add source timestamps.
- Add role-based access if private student data is introduced.
- Add request logging and trace review.
- Add more evaluation questions before public deployment.
