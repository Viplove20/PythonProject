import asyncio
import os

from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_core import Image
from autogen_ext.models.ollama import OllamaChatCompletionClient
from autogen_ext.tools.mcp import StdioServerParams, McpWorkbench, mcp_server_tools


#setting up mcp params

async def main():
    key= os.getenv("API_KEY")
    model_client = OllamaChatCompletionClient(
        #model="llava:7b-v1.5-q4_K_M",  # Ollama vision model
        model="qwen2.5:7b",
        base_url="http://localhost:11434/v1",  # Local Ollama server
        api_key=key,  # ollama
    )

    mcp_server_params = StdioServerParams(command="npx",
                                          args=[
                                              "-y",
                                              "@modelcontextprotocol/server-filesystem",
                                              "C:/Users/viplo/PycharmProjects/PythonProject"]
                                          )

    # starting the mcp server
    #fs_workbench = McpWorkbench(mcp_server_params)
    tools = await mcp_server_tools(mcp_server_params)

    #agent-1
    tutor = AssistantAgent(
        name="MathematicsTutor",
        model_client=model_client,
        tools=tools,
        system_message="You are a expert in Mathematics. You help students to understand the mathematics and solve Maths problems. Ask follow up questions. You have access to file system. When User says 'THank You' you acknowledge it and say 'COMPLETE' and terminate.")

    # agent-2 : Human
    user_proxy = UserProxyAgent(name="Student")

    team = RoundRobinGroupChat(participants=[tutor, user_proxy], termination_condition= TextMentionTermination("COMPLETE"))

    await Console(team.run_stream(task="WHat is Pythagoras Theorem? Create a text file with your answer"))
    await model_client.close()

asyncio.run(main())
