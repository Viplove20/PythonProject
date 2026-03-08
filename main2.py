import asyncio

from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.ui import Console

from autogen_agentchat.agents import AssistantAgent
from autogen_core import Image
from autogen_ext.models.ollama import OllamaChatCompletionClient

async def main():
    key = os.getenv("API_KEY")
    model_client = OllamaChatCompletionClient(
        model="llava:7b-v1.5-q4_K_M",  # Ollama vision model
        base_url="http://localhost:11434/v1",  # Local Ollama server
        api_key=key,  # API key
    )

    assistant = AssistantAgent(name="multiModel",model_client=model_client)
    image = Image.from_file("C:/Users/viplo/OneDrive/Desktop/fallbackImage.jpg")
    multi_modal_msg = MultiModalMessage(
        content=["what do you se in this image", image], source="user"
    )

    await Console(assistant.run_stream(task=multi_modal_msg))
    await model_client.close()

asyncio.run(main())
