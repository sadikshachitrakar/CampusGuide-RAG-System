# Architecture

```text
Question
  |
Graph state
  |
route_question
  |
call_tool
  |
grade_context
  |-----------------|
rewrite_question   generate_answer
  |                 |
call_tool          verify_answer
  |                 |
grade_context      final_or_escalate
```

## Tools

```text
search_campus_docs
lookup_office
lookup_deadline
lookup_program
calculate_days_until
```

## Data paths

```text
data/raw/               unstructured files
data/structured/        CSV lookup tables
chroma_db/              persistent vector index
data/eval/              evaluation questions
```
