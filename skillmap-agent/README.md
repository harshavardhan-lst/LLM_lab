# SkillMap AI Career Agent

A beginner-friendly LangChain agent that researches industry skill demand and
finds job opportunities in India. This is a standalone Python adaptation of the
Building AI Agents with LangChain session.

## Setup (Windows PowerShell)

From the repository root:

```powershell
cd skillmap-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On Linux/macOS, use `source .venv/bin/activate` and `cp .env.example .env`.

Add your API keys to `.env` (never commit them):

- Google Gemini: https://aistudio.google.com/
- Tavily: https://tavily.com/
- RapidAPI: https://rapidapi.com/ (subscribe to JSearch as needed).

The model defaults to the session's Gemini 2.5 Flash. Change GEMINI_MODEL if your
account requires another compatible Gemini model. APIs are subject to quotas
and potentially paid usage.

## Run

```powershell
python skillmap.py
python skillmap.py --query "What is the demand for Generative AI and are there entry-level jobs in India?"
python skillmap.py --debug
```

Debug mode displays agent messages and tool outputs; avoid using it with private
queries or in shared environments.

## How it works

1. Gemini interprets the user's question.
2. The agent chooses Tavily for industry research and/or JSearch for job search.
3. The custom `@tool` function calls JSearch using a skill and location.
4. Tool results are returned to the LLM. The agent can make additional calls.
5. Gemini generates an evidence-based response with source and application links.

## Sample questions

- What is the demand for RAG and LangChain skills?
- Find Python developer internships in Hyderabad.
- Compare DevOps and GenAI skills for entry-level jobs in India.

## Limitations

This version does not include conversational memory: each question is independent.
The job search targets India; experience filters are not guaranteed to exclude senior
roles. Verify employer requirements and availability before applying. Tool responses
and generated answers may contain errors. Questions and search results are processed
by external API providers; avoid sending private information. The example environment
file contains placeholders only.
