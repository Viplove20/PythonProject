import asyncio

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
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

    assistant1 = AssistantAgent(name="MathematicsTutor",model_client=model_client, system_message="You are a expert in Mathematics. You help students to understand the mathematics and solve Maths problems. Ask follow up questions.")
    assistant2 = AssistantAgent(name="Student", model_client=model_client, system_message="You are a curious student with special interest in Matematics. Ask follow up questions.")

    team = RoundRobinGroupChat(participants=[assistant2, assistant1], termination_condition= MaxMessageTermination(max_messages= 6))

    await Console(team.run_stream(task="how to solve quadratic equations?"))
    await model_client.close()

asyncio.run(main())
