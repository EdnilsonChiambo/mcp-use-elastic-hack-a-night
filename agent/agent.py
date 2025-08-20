"""
This example demonstrates a dynamic, multi-step agent workflow
using a custom ServerManager.
"""

import json
import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from .server_manager import ElasticServerManager
from mcp_use import MCPClient, MCPAgent

# Load environment variables from .env file
load_dotenv()

CONFIG_FILE_ENV = "MCP_CONFIG_FILE"  # optional env var to point at a JSON config
DEFAULT_CONFIG_FILE = "browser_mcp.json"  # example default

client: MCPClient

# Try to load client from a config file if available
config_path = os.getenv(CONFIG_FILE_ENV)
if not config_path and os.path.exists(DEFAULT_CONFIG_FILE):
    config_path = DEFAULT_CONFIG_FILE

if config_path and os.path.exists(config_path):
    client = MCPClient.from_config_file(os.path.abspath(config_path))
else:
    client = MCPClient(config={})

server_manager = ElasticServerManager(mcp_client=client)

search_agent = MCPAgent(
    llm=ChatAnthropic(model="claude-3-5-haiku-20241022"),  # Smaller model with lower token limits
    use_server_manager=True,
    client=client,
    server_manager=server_manager,
)

# Eagerly initialize and optionally connect servers described by an external
# JSON config embedded inside an Elasticsearch search result or a file path env.
async def preload_servers_from_search_or_file(raw_config: dict | None = None):
    await server_manager.initialize()
    if raw_config:
        await server_manager.add_and_connect_from_config(raw_config)
