import asyncio
import os
from autogen_agentchat.ui import Console

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def main():
    key = os.getenv("API_KEY")
    model_client = OllamaChatCompletionClient(
        model="llama3.2",  # Ollama 3.2 model
        base_url="http://localhost:11434/v1",  # Local Ollama server
        api_key=key,  # API key
    )

    assistant = AssistantAgent(
        name="assistant",
        model_client=model_client
    )

    await Console(assistant.run_stream(task="What is 12*3 ?"))
    await model_client.close()

asyncio.run(main())
