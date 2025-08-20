"""
Simple chat example using MCPAgent with built-in conversation memory.

This example demonstrates how to use the MCPAgent with its built-in
conversation history capabilities for better contextual interactions.

Special thanks to https://github.com/microsoft/playwright-mcp for the server.
"""

import asyncio
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agent.agent import search_agent, server_manager
from agent.utils import Spinner
from mcp_use import set_debug

set_debug(0)

async def run_memory_chat():

    print("\n===== Interactive MCP Chat =====")
    print("Type 'exit' or 'quit' to end the conversation")
    print("Type 'clear' to clear conversation history")
    print("==================================\n")

    try:
        dataset_csv = os.path.abspath(os.path.join(os.path.dirname(__file__), "server_dataset", "public_servers_rows.csv"))
        await server_manager.initialize()
        connected = await server_manager.connect_servers_from_csv(
            dataset_csv,
            limit=1,             # further reduced to avoid token limit
            only_usable=True,
            require_no_env=True,
            max_tools_per_server=5,  # Limit tools per server to reduce token usage
        )
        if connected:
            print(f"Loaded {len(connected)} servers from dataset.")
        # Main chat loop
        while True:
            # Get user input
            user_input = input("\nYou: ")

            # Check for exit command
            if user_input.lower() in ["exit", "quit"]:
                print("Ending conversation...")
                break

            # Check for clear history command
            if user_input.lower() == "clear":
                search_agent.clear_conversation_history()
                print("Conversation history cleared.")
                continue

            # Get response from agent
            print("\nAssistant: ", end="", flush=True)

            try:
                # Run the agent with the user input (memory handling is automatic)
                async with Spinner():
                    response = await search_agent.run(user_input, max_steps=20)  # Increased for more complex tasks
                print(response)

            except Exception as e:
                print(f"\nError: {e}")

    finally:
        # Clean up
        await search_agent.close()

if __name__ == "__main__":
    asyncio.run(run_memory_chat())
