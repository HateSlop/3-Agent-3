#!/usr/bin/env python
# coding: utf-8

# In[16]:


from dotenv import load_dotenv
import os

load_dotenv()

# 환경 변수에서 API 키 읽기 (사전에 export/setx 완료해야 함)
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

if TAVILY_API_KEY is None:
    print("TAVILY_API_KEY 환경변수가 설정되지 않았습니다.")
else:
    print("Tavily API key loaded successfully!")


# In[17]:


from langchain_community.tools.tavily_search import TavilySearchResults

tavily_tool = TavilySearchResults(
    api_key=TAVILY_API_KEY,
    max_results=5
)


# In[18]:


from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_openai import ChatOpenAI
from langchain import hub

llm = ChatOpenAI(model="gpt-4o-mini")   
tools=[tavily_tool]
prompt = hub.pull("hwchase17/openai-functions-agent")

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


# In[20]:


response = agent_executor.invoke({"input": "서울 평양냉면 맛집 3곳 추천해줘"})



# In[21]:


print(response["output"])


# In[22]:


response = agent_executor.invoke({"input": "잉글랜드 프리미어리그 역대 득점 순위 top10"})


# In[23]:


print(response["output"])

