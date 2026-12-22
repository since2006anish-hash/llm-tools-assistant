from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool


load_dotenv()

class ResearchResponse(BaseModel):
    topic:str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite",
    max_retries=2,)
parser = PydanticOutputParser(pydantic_object = ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            you are a research assistant that will help generate a research paper.
            Answer the user query and use necessary tools.
            Wrap the output in this format and provide no other text\n{format_instructions}

            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human","{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions = parser.get_format_instructions())

tools = [search_tool]
agent = create_tool_calling_agent(

    llm = llm,
    prompt = prompt,
    tools = tools
)


agent_executor = AgentExecutor(agent = agent, tools = tools, verbose = True)
query = input("What can I help you research?")
raw_response = agent_executor.invoke({"query":"What is the capital of Nepal?"})

output = raw_response.get("output")
if isinstance(output, list):
    output = output[0]["text"]

structured_response = parser.parse(output)
print(structured_response)