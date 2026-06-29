from mcp.server.fastmcp import FastMCP

from campusguide.tools import (
    calculate_days_until_raw,
    lookup_deadline_raw,
    lookup_office_raw,
    lookup_program_raw,
    search_campus_docs_raw,
)

mcp = FastMCP("CampusGuide")


@mcp.tool()
def search_campus_docs(query: str) -> str:
    return search_campus_docs_raw(query)


@mcp.tool()
def lookup_office(office_name: str) -> str:
    return lookup_office_raw(office_name)


@mcp.tool()
def lookup_deadline(event: str) -> str:
    return lookup_deadline_raw(event)


@mcp.tool()
def lookup_program(program_query: str) -> str:
    return lookup_program_raw(program_query)


@mcp.tool()
def calculate_days_until(date_string: str) -> str:
    return calculate_days_until_raw(date_string)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
