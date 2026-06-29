from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from campusguide.config import settings
from campusguide.retriever import retrieve_docs


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 1}


def _rank_rows(df: pd.DataFrame, query: str, columns: list[str]) -> pd.DataFrame:
    if df.empty:
        return df

    query_tokens = _tokens(query)

    def score_row(row) -> int:
        text = " ".join(str(row.get(col, "")) for col in columns)
        row_tokens = _tokens(text)
        return len(query_tokens.intersection(row_tokens))

    ranked = df.copy()
    ranked["_score"] = ranked.apply(score_row, axis=1)
    ranked = ranked.sort_values("_score", ascending=False)
    ranked = ranked[ranked["_score"] > 0]
    return ranked.drop(columns=["_score"], errors="ignore")


def search_campus_docs_raw(query: str, k: int = 5) -> str:
    docs = retrieve_docs(query, k=k)

    if not docs:
        return "No relevant campus documents found."

    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_text = f", page {page}" if page is not None else ""
        content = doc.page_content[:1200].strip()
        blocks.append(f"[Doc {index} | Source: {source}{page_text}]\n{content}")

    return "\n\n".join(blocks)


def lookup_office_raw(office_name: str) -> str:
    df = _read_csv(settings.structured_data_dir / "offices.csv")
    ranked = _rank_rows(df, office_name, ["office_name", "description", "hours", "location"])

    if ranked.empty:
        return f"No matching office found for: {office_name}"

    return ranked.head(3).to_json(orient="records")


def lookup_deadline_raw(event: str) -> str:
    df = _read_csv(settings.structured_data_dir / "deadlines.csv")
    ranked = _rank_rows(df, event, ["event", "description", "source"])

    if ranked.empty:
        return f"No matching deadline found for: {event}"

    return ranked.head(3).to_json(orient="records")


def lookup_program_raw(program_query: str) -> str:
    df = _read_csv(settings.structured_data_dir / "programs.csv")
    ranked = _rank_rows(df, program_query, ["program_name", "requirement_type", "details"])

    if ranked.empty:
        return f"No matching program information found for: {program_query}"

    return ranked.head(5).to_json(orient="records")


def calculate_days_until_raw(date_string: str) -> str:
    target = datetime.strptime(date_string, "%Y-%m-%d").date()
    days = (target - date.today()).days

    if days == 0:
        return f"{date_string} is today."
    if days > 0:
        return f"{days} days remaining until {date_string}."
    return f"{abs(days)} days have passed since {date_string}."


def extract_first_date(payload: str) -> str | None:
    match = re.search(r"\d{4}-\d{2}-\d{2}", payload)
    if match:
        return match.group(0)

    try:
        data = json.loads(payload)
    except Exception:
        return None

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                value = item.get("date")
                if isinstance(value, str) and re.match(r"\d{4}-\d{2}-\d{2}", value):
                    return value

    return None


@tool
def search_campus_docs(query: str) -> str:
    """Search campus documents for course, syllabus, policy, admission, catalog, and requirement questions."""
    return search_campus_docs_raw(query)


@tool
def lookup_office(office_name: str) -> str:
    """Look up office contact details, hours, location, email, phone, and service area."""
    return lookup_office_raw(office_name)


@tool
def lookup_deadline(event: str) -> str:
    """Look up academic or administrative deadlines such as add/drop, payment, registration, or graduation."""
    return lookup_deadline_raw(event)


@tool
def lookup_program(program_query: str) -> str:
    """Look up structured program requirements, core courses, electives, and related academic details."""
    return lookup_program_raw(program_query)


@tool
def calculate_days_until(date_string: str) -> str:
    """Calculate how many days remain until a date in YYYY-MM-DD format."""
    return calculate_days_until_raw(date_string)


CAMPUS_TOOLS = [
    search_campus_docs,
    lookup_office,
    lookup_deadline,
    lookup_program,
    calculate_days_until,
]
