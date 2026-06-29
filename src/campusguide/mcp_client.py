from langchain_mcp_adapters.client import MultiServerMCPClient


async def load_mcp_tools():
    client = MultiServerMCPClient(
        {
            "campusguide": {
                "command": "python",
                "args": ["src/mcp_server.py"],
                "transport": "stdio",
            }
        }
    )
    return await client.get_tools()
