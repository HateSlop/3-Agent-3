#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install -q tavily-python')


# In[2]:


from langchain_community.tools.tavily_search import TavilySearchResults
import os

tavily_tool = TavilySearchResults(
    api_key=os.environ["TAVILY_API_KEY"],
    max_results=5
)


# In[3]:


from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain import hub


# In[4]:


llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
tools=[tavily_tool]
prompt = hub.pull("hwchase17/openai-functions-agent")

agent = create_openai_tools_agent(
    llm=llm,
    tools=tools,
    prompt=prompt,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
)


# ---

# In[5]:


result_weather = agent_executor.invoke({
    "input": "내일 서울에 비 올 가능성 있는지 최신 정보 기준으로 요약해서 알려줘."
})

print("\n=== 내일 서울 날씨 요약 ===\n")
print(result_weather["output"])


# In[6]:


result_nv = agent_executor.invoke({
    "input": "NVIDIA 최근 1~2주 주요 뉴스만 3줄로 요약해줘."
})

print("\n=== NVIDIA 뉴스 요약 ===\n")
print(result_nv["output"])


# In[10]:


agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=False,
)

result_restaurant = agent_executor.invoke({
    "input": "대흥역 최신 맛집 3곳 추천해줘. 각 식당마다 한 줄 특징, 대표 메뉴 1~2개를 알려줘."
})

print("\n=== 맛집 요약 ===\n")
print(result_restaurant["output"])


# In[ ]:




