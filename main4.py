import asyncio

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

    tutor = AssistantAgent(name="MathematicsTutor",model_client=model_client, system_message="You are a expert in Mathematics. You help students to understand the mathematics and solve Maths problems. Ask follow up questions. When User says 'THank You' you acknowledge it and say 'COMPLETE' and terminate.")
    user_proxy = UserProxyAgent(name="Student")

    team = RoundRobinGroupChat(participants=[user_proxy, tutor], termination_condition= TextMentionTermination("COMPLETE"))

    await Console(team.run_stream(task="WHat is Pythagoras Theorem?"))
    await model_client.close()

asyncio.run(main())
