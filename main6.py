import asyncio
import json

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_core import Image
from autogen_ext.models.ollama import OllamaChatCompletionClient

async def main():
    key = os.getenv("API_KEY")
    model_client = OllamaChatCompletionClient(
        model="llava:7b-v1.5-q4_K_M",  # Ollama vision model
        base_url="http://localhost:11434/v1",  # Local Ollama server
        api_key=key,  # API key
    )

    agent1 = AssistantAgent(name="HelperAgent",model_client=model_client)
    agent2 = AssistantAgent(name="BackUpAgent", model_client=model_client)


    await Console(agent1.run_stream(task="My favourite colour is blue."))
    state = await agent1.save_state()
    with open("memory.json" , "w") as f:
        json.dump(state, f, default= str)

    with open("memory.json" , "r") as f:
        saved_state = json.load(f)

    await agent2.load_state(saved_state)
    await Console(agent2.run_stream(task="What is my favourite colour?"))
    await model_client.close()

asyncio.run(main())
