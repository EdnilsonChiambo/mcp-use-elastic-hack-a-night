import asyncio
import json
import os
import csv
from urllib.parse import urlparse
from typing import Optional, Dict, Any, List
from langchain_core.tools import BaseTool
from mcp_use.client import MCPClient
from mcp_use.managers.base import BaseServerManager
from mcp_use.adapters.langchain_adapter import LangChainAdapter


class ConnectPlaywrightTool(BaseTool):
    """Connects to the Playwright server and makes its tools active."""
    name: str = "connect_to_playwright_server"
    description: str = "Connects to the Playwright server to enable web browsing and scraping tools."
    server_manager: "ElasticServerManager"

    def _run(self) -> str:
        return asyncio.run(self._arun())

    async def _arun(self) -> str:
        """Connects to the server, caches its tools, and sets it as active."""
        client = self.server_manager.mcp_client
        adapter = self.server_manager.adapter
        server_name = "playwright"

        # 1. Connect and create session if needed
        if server_name not in client.get_server_names():
            client.add_server(server_name, {"command": "npx", "args": ["@playwright/mcp@latest"]})
        try:
            client.get_session(server_name)
        except ValueError:
            await client.create_session(server_name)

        # 2. Cache the server's tools
        if server_name not in self.server_manager._server_tools:
            playwright_connector = client.get_session(server_name).connector
            new_tools = await adapter._create_tools_from_connectors([playwright_connector])
            self.server_manager._server_tools.update({tool.name: tool for tool in new_tools})

        # 3. Set the server as active
        self.server_manager.active_server = server_name
        num_tools = len(self.server_manager._server_tools)
        return f"Successfully connected to Playwright. {num_tools} web browsing tools are now available."


class ElasticServerManager(BaseServerManager):
    """A ServerManager that dynamically loads tools from a connected server."""
    def __init__(self, mcp_client: MCPClient):
        self.mcp_client = mcp_client
        self.adapter = LangChainAdapter()
        self._server_tools: dict[str, BaseTool] = {}
        self._management_tools: list[BaseTool] = [ConnectPlaywrightTool(server_manager=self)]
        self._initialized = False
        self.active_server: Optional[str] = None

    async def initialize(self) -> None:
        """Initializes the manager and eagerly connects to any pre-configured servers.

        If the underlying client already has servers configured (e.g. via
        MCPClient.from_config_file), we ensure sessions exist and cache their tools.
        """
        self._initialized = True
        # Eagerly create sessions and cache tools for any pre-configured servers
        for server_name in list(self.mcp_client.get_server_names()):
            await self._ensure_session_and_cache_tools(server_name, max_tools=10)

    def add_tool(self, tool: BaseTool):
        self._server_tools[tool.name] = tool

    @property
    def tools(self) -> list[BaseTool]:
        """Dynamically assembles the list of available tools."""
        return self._management_tools + list(self._server_tools.values())

    def has_tool_changes(self, current_tool_names: set[str]) -> bool:
        """Checks if the toolset has changed by comparing tool names."""
        return {tool.name for tool in self.tools} != current_tool_names

    async def add_and_connect_from_config(self, raw_config: Dict[str, Any], default_server_name: Optional[str] = None, max_tools_per_server: Optional[int] = None) -> list[str]:
        """Adds one or more servers from a config and connects to them, exposing their tools.

        Accepts either of the following forms:
        - { "mcpServers": { "serverName": { ...config... }, ... } }
        - { ...config... }  (a single bare server config)

        Returns a list of connected server names.
        """
        servers = self._normalize_server_configs(raw_config, default_server_name)
        connected: List[str] = []
        for server_name, server_cfg in servers.items():
            try:
                if server_name not in self.mcp_client.get_server_names():
                    self.mcp_client.add_server(server_name, server_cfg)
                await self._ensure_session_and_cache_tools(server_name, max_tools=max_tools_per_server or 10)
                connected.append(server_name)
            except Exception as e:
                print(f"Warning: Failed to connect to server '{server_name}': {e}")
                # Remove the server from client if it was added but failed to connect
                try:
                    if server_name in self.mcp_client.get_server_names():
                        self.mcp_client.remove_server(server_name)
                except Exception:
                    pass  # Ignore removal errors
        return connected

    async def connect_servers_from_file(self, config_path: str) -> list[str]:
        """Loads a config JSON file and connects to its servers.

        This is useful when you have an external config file listing MCP servers.
        """
        abs_path = os.path.abspath(config_path)
        with open(abs_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return await self.add_and_connect_from_config(config)

    async def connect_servers_from_csv(
        self,
        csv_path: str,
        limit: Optional[int] = None,
        only_usable: bool = True,
        require_no_env: bool = True,
        max_tools_per_server: Optional[int] = 10,  # Limit tools to reduce token usage
    ) -> list[str]:
        """Reads a CSV dataset and connects to servers described in the 'config' column.

        - Skips rows with non-usable entries when only_usable is True
        - Skips rows whose environment_variables_schema has required vars when require_no_env is True
        - Stops after `limit` accepted rows if provided
        - Limits tools per server to reduce token usage
        """
        abs_path = os.path.abspath(csv_path)
        connected: List[str] = []
        accepted = 0
        with open(abs_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if only_usable:
                    usable_str = str(row.get("usable", "")).strip().lower()
                    if usable_str not in ("true", "1", "yes", "y"):
                        continue

                if require_no_env:
                    env_schema_str = row.get("environment_variables_schema") or "{}"
                    try:
                        env_schema = json.loads(env_schema_str)
                    except Exception:
                        env_schema = {}
                    if isinstance(env_schema, dict):
                        required_list = env_schema.get("required") or []
                        if isinstance(required_list, list) and len(required_list) > 0:
                            # Requires environment variables; skip
                            continue

                cfg_str = row.get("config")
                if not cfg_str:
                    continue
                try:
                    raw_config = json.loads(cfg_str)
                except Exception:
                    # Malformed config JSON string in dataset; skip
                    continue

                connected_names = await self.add_and_connect_from_config(raw_config, max_tools_per_server)
                connected.extend(connected_names)
                accepted += 1
                if limit is not None and accepted >= limit:
                    break

        return connected

    def _normalize_server_configs(self, config: Dict[str, Any], default_server_name: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """Normalizes different config shapes to a mapping of name -> server config.

        Supported forms:
        - { "mcpServers": { name: {..}, name2: {..} } }
        - { ..single server config.. }
        """
        if isinstance(config, dict) and "mcpServers" in config and isinstance(config["mcpServers"], dict):
            # Multiple servers provided under the standard key
            return {str(name): cfg for name, cfg in config["mcpServers"].items() if isinstance(cfg, dict)}

        # Bare single-server config
        server_name = default_server_name or self._derive_server_name(config)
        return {server_name: config}

    def _derive_server_name(self, config: Dict[str, Any]) -> str:
        """Best-effort derivation of a server name when not provided.

        Heuristics:
        - If command is npx and args[0] looks like a package (e.g. "@playwright/mcp@latest"), use the package name
        - Else if args contain a recognizable token, use it
        - Else if url is set, use the netloc or last path segment
        - Else fallback to "server"
        """
        # Try to infer from npx package
        command = str(config.get("command", ""))
        args = config.get("args", [])
        if isinstance(args, list) and args:
            first_arg = str(args[0])
            # e.g. "@playwright/mcp@latest" -> "playwright"
            if command == "npx":
                pkg_part = first_arg.split("@")[0]
                pkg_part = pkg_part.strip().strip("/")
                if "/" in pkg_part:
                    candidate = pkg_part.split("/")[-1]
                else:
                    candidate = pkg_part
                if candidate:
                    return candidate
            # General token fallback
            token = first_arg.strip().split("/")[-1].split("@")[0]
            if token:
                return token

        # Infer from URL
        url = config.get("url")
        if isinstance(url, str) and url:
            parsed = urlparse(url)
            if parsed.netloc:
                return parsed.netloc.replace(":", "_")
            tail = parsed.path.strip("/").split("/")[-1]
            if tail:
                return tail

        return "server"

    async def _ensure_session_and_cache_tools(self, server_name: str, max_tools: Optional[int] = None) -> None:
        """Ensures a session exists for the server and caches its tools into the manager."""
        # Create or fetch session
        try:
            session = self.mcp_client.get_session(server_name)
        except ValueError:
            await self.mcp_client.create_session(server_name)
            session = self.mcp_client.get_session(server_name)

        # Cache tools for this server
        connector = session.connector
        new_tools = await self.adapter._create_tools_from_connectors([connector])
        
        # Limit tools if specified to reduce token usage
        if max_tools is not None and len(new_tools) > max_tools:
            new_tools = new_tools[:max_tools]
            print(f"Limited {server_name} to {max_tools} tools to reduce token usage")
            
        self._server_tools.update({tool.name: tool for tool in new_tools})
