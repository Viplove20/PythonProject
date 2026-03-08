import asyncio
from logging import critical

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat, SelectorGroupChat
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

    researcher = AssistantAgent(name="ResearcherAgent",model_client=model_client, system_message="You are a expert in Research. Your role is to gather information and provide research findings ONLY. Do not write articles. Just provide research data and facts.")
    writer = AssistantAgent(name="WriterAgent", model_client=model_client, system_message="You are a writer. YOur role is to collect research information and create a well written article.Wait for the research to be provided, then write the content.")
    critic = AssistantAgent(name="CriticsAgent", model_client=model_client, system_message="YOu are a critic. Review the article and provide feedback. Say 'TERMINATE' when satisfied with the final result.")

    terminate_max_messages = MaxMessageTermination(max_messages=5)
    terminate_text_content = TextMentionTermination("TERMINATE")
    terminate = terminate_max_messages | terminate_text_content
    team = SelectorGroupChat(participants=[researcher, writer, critic], model_client=model_client, allow_repeated_speaker=True , termination_condition= terminate )

    await Console(team.run_stream(task="Reaserch Electric Vehicles and write an article on future of Electric Vehicles -EVs."))
    await model_client.close()

asyncio.run(main())
