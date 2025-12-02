#!/usr/bin/env python
# coding: utf-8

# ### 🚀 3주차 과제: 나만의 문제 해결사 Agent 만들기
# 
# **🎯 목표:** 오늘 배운 내용을 바탕으로, 자신만의 실용적인 Tool을 직접 만들고 Agent에 연결하여 문제를 해결해 봅니다.
# 
# **📌 요구사항:**
# 1.  **새로운 Tool 정의:** 수업에서 다룬 것 외에, 자신만의 아이디어로 새로운 Tool 함수를 1개 이상 정의하세요. (아래 아이디어 목록 참고)
# 2.  **라이브러리 활용:** `datetime`, `random`, `os` 등 Python 기본 라이브러리나, `BeautifulSoup4`와 같은 외부 라이브러리를 자유롭게 활용하세요.
# 3.  **Agent 구현:** 정의한 Tool을 LangChain Agent에 연결하고, `AgentExecutor`로 실행하세요.
# 4.  **시연:** 만든 Agent가 자연어 질문에 따라 Tool을 사용하여 답변하는 과정을 보여주는 코드 실행 결과를 포함하세요.
# 
# **💡 아이디어 영감 리스트:**
# - **오늘 날짜/시간/요일 알려주기 Agent:** `datetime` 라이브러리 활용
# - **로또 번호 생성기 Agent:** `random` 라이브러리 활용
# - **현재 폴더 파일 목록 보여주기 Agent:** `os` 라이브러리 활용
# - **간단한 웹사이트 제목 크롤링 Agent:** `requests`와 `BeautifulSoup4` 활용
# 
# **✅ 제출물:** 전체 실행 코드가 담긴 Jupyter Notebook (`.ipynb`) 파일

# ---
# ### 1. 설정 및 라이브러리 설치

# In[2]:


#  기본 설정: 패키지 설치 및 API 키 설정
get_ipython().system('pip install openai requests beautifulsoup4')


# In[3]:


import openai
import os
import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.tools import tool
from langchain import hub
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4-turbo", temperature=0)
prompt = hub.pull("hwchase17/openai-functions-agent")


# ---
# ### 💻 Tool1: 라이브러리 활용 Tool - 웹페이지 제목(title) 크롤링

# In[4]:


@tool
def get_page_title(url: str)->str:
    """
    주어진 웹페이지 URL에서 <title> 태그를 크롤링하여 페이지 제목을 반환합니다.

    사용 예시:
    - 'https://www.naver.com' 의 제목을 알고 싶을 때
    - 'https://www.google.com' 의 페이지 제목이 무엇인지 궁금할 때

    인자:
        url: str
            - 반드시 하나의 웹사이트 주소여야 합니다.
            - 'naver.com' 처럼 스킴이 없는 경우, 자동으로 'https://'를 붙여서 시도합니다.

    반환:
        str: 크롤링에 성공하면 페이지 제목, 실패하면 오류 메세지를 한국어로 설명합니다.
    """
    try:
        # 스킴이 없는 경우
        if not url.startswith("http://") and not url.startswith("https://"):
            url = "https://" + url

        reponse = requests.get(url, timeout=5)
        reponse.raise_for_status()

        html = reponse.text
        soup = BeautifulSoup(html, "html.parser")
        title_tag = soup.find("title")

        if title_tag and title_tag.text.strip():
            return f"페이지 제목: {title_tag.text.strip()}"
        else:
            return "이 페이지에서는 <title> 태그를 찾지 못했습니다."
    except Exception as e:
        return f"페이지 제목을 가져오는 중 오류가 발생했습니다: {e}"

# Agent 생성 및 실행
tools = [get_page_title]
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke({"input": "https://news.jtbc.co.kr/article/NB12273106 의 페이지 제목 알려줘"})


# ---
# ### 💻 실습 2: MBTI 기반 조언 Tool

# In[6]:


@tool
def mbti_advice(mbti: str, situation: str="")-> str:
    """
    MBTI 유형과 상황 설명을 입력받아, 그 유형에 맞는 조언을 제공합니다.

    인자:
        mbti: str
            - 4글자 MBTI 유형 (예: 'INFP', 'ENTJ', 'ISTJ')
            - 대소문자 구분 없이 입력해도 됩니다.
        situation: str (optional)
            - 선택 사항. 현재 상황을 간단히 설명하면, 그 내용에 맞춰 조언을 조금 더 구체적으로 해줍니다.
            - 예: '시험 기간이라서 과제가 너무 많아', '사람 많은 자리에서 발표를 해야 해'

    반환:
        str: 해당 MBTI 유형의 일반적인 성향을 바탕으로 한 짧은 조언 메시지.
    """
    try:
        mbti_key = mbti.upper()

        base_advice = {
        "INFP": "자신의 가치와 감정을 존중하는 타입이에요. 시간을 정해두고 집중할 구간과 쉬는 구간을 분리하면 도움이 됩니다.",
        "INFJ": "깊이 있는 생각과 계획을 잘하는 타입이에요. 우선순위를 정해 한 가지씩 완성해 나가는 것이 마음의 부담을 줄여줍니다.",
        "INTP": "논리와 개념을 정리하는 능력이 뛰어난 타입이에요. 전체 구조를 이해한 후 세부 단계를 설계하면 효율이 높아집니다.",
        "INTJ": "목표 설정과 장기 계획 능력이 뛰어나요. 큰 목표를 작은 단계로 나누어 진행하면 스트레스가 줄어듭니다.",
        "ISFP": "감각과 분위기에 민감해서 현재의 경험을 중요하게 여겨요. 무리가 가지 않는 범위에서 매일 조금씩 해보는 것이 좋습니다.",
        "ISFJ": "책임감이 강하고 성실한 타입이에요. 체크리스트로 진행 상황을 관리하면 성취감과 안정감을 모두 얻을 수 있습니다.",
        "ISTP": "직접 해보면서 배우는 데 강점이 있어요. 필요한 자료를 미리 받아놓고, 단번에 결과를 만들어보는 방식이 잘 맞습니다.",
        "ISTJ": "체계적이고 신뢰도 높은 타입이에요. 명확한 계획과 일정표가 있으면 부담이 크게 줄어듭니다.",
        "ENFP": "열정과 창의력이 풍부해요. 하고 싶은 게 많을 때는 ‘오늘 한 가지’만 선택해 집중해보는 것이 좋아요.",
        "ENFJ": "사람과 관계를 중요하게 생각해요. 주변 사람을 돕는 만큼 자신에게도 응원의 시간을 주세요. 자기 돌봄이 중요합니다.",
        "ENTP": "아이디어와 토론을 즐기는 타입이에요. 다양한 생각이 떠오르지만, 지금 가장 중요한 한두 개를 골라 실행해보면 훨씬 효과적입니다.",
        "ENTJ": "결단력과 리더십이 강해요. 목표를 명확히 정의하고, 실천 가능한 단계를 설정하면 성과에 빨리 도달할 수 있습니다.",
        "ESFP": "즐거움과 경험을 중요하게 여겨요. 해야 할 일도 작은 미션처럼 게임화하면 동기부여가 높아질 수 있습니다.",
        "ESFJ": "타인을 챙기는 마음이 큰 타입이에요. 누군가와 함께 일정 계획을 공유하거나 협력하면 안정감이 생깁니다.",
        "ESTP": "즉흥성과 행동력이 강점이에요. 먼저 시작하고 진행하면서 조정하는 방식이 잘 맞습니다. 작은 목표라도 바로 실천해보세요.",
        "ESTJ": "조직적이고 논리적인 타입이에요. 시간 블록 단위로 하루 계획을 나누면 만족도가 높아지고 효율도 좋아집니다."
        }

        core = base_advice.get(mbti_key)
        if situation:
            return f"MBTI: {mbti_key}\n상황: {situation}\n\n조언: {core}\n지금 상황에서는, 이 성향을 살리면서 한 걸음만 실천할 수 있는 작은 행동을 정해보세요."
        else:
            return f"MBTI: {mbti_key}\n\n조언: {core}"
    except Exception as e:
        return f"MBTI 처리 중 오류가 발생했습니다: {e}"

# Agent 생성 및 실행
tools = [get_page_title, mbti_advice]
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

agent_executor.invoke({
    "input": "나는 INFP인데, 시험 기간에 과제가 너무 많아서 회피하고 싶어. 나한테 맞는 공부 계획 조언해줘."
})


# In[7]:


# 3. Agent 실행 (Tool 선택 능력 확인)

agent_executor.invoke({"input": "https://m.sports.naver.com/kbaseball/article/477/0000581974 의 페이지 제목 알려줘"})

agent_executor.invoke({"input": "ENFJ인데 주변 사람 챙기느라 정작 내 일 처리가 잘 안 돼."})

