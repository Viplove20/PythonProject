import asyncio

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from autogen_agentchat.agents import AssistantAgent
from autogen_core import Image
from autogen_ext.agents.web_surfer import MultimodalWebSurfer
from autogen_ext.models.ollama import OllamaChatCompletionClient

async def main():
    key = os.getenv("API_KEY")
    model_client = OllamaChatCompletionClient(
        model="llava:7b-v1.5-q4_K_M",  # Ollama vision model
        base_url="http://localhost:11434/v1",  # Local Ollama server
        api_key=key,  # API key
    )

    web_surfer_agent = MultimodalWebSurfer(name="WebSurfer",
                                           model_client=model_client,
                                           headless=False,
                                           animate_actions=True
                                           )

    team = RoundRobinGroupChat(participants=[web_surfer_agent], max_turns=3)
    await Console(team.run_stream(task="Go to Apple website and list down the prices of all the available iphones models in a tabular format"))
    await model_client.close()

asyncio.run(main())
