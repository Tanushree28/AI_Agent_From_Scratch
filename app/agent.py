  # app/agent.py
import os
import json
import re
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# New agent API
try:
    from langchain.agents import create_agent
except ImportError:
    from langchain.agents.agent import create_agent  # type: ignore

from tools import (
    search_tools,
    wiki_tool,
    savejson_tool,
    loadurl_tool,
    save_tools,
)

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN") or ""


class ResearchResponse(BaseModel):
    topic: str
    style: str = Field(description="One of: explainer, news, pros & cons, timeline")
    summary: str
    sources: list[str]
    tools_used: list[str]
    why_these_sources: list[str] = Field(default_factory=list, description="2-3 bullets")
    freshness_notes: str = Field(default="", description="What is fresh/stale")


SYSTEM_PROMPT = """You are a careful research assistant. You can use tools to search, fetch a URL, and save JSON/TXT.

You MUST return your final answer as a JSON block wrapped in ```json ... ``` that matches this schema:
```json
{
  "topic": "...",
  "style": "explainer|news|pros & cons|timeline",
  "summary": "...",
  "sources": ["https://...", "https://...", "https://..."],
  "tools_used": ["Search", "Wikipedia", ...],
  "why_these_sources": ["...", "..."],
  "freshness_notes": "..."
}
```

Rules:
- Include at least 3 source URLs in "sources" (deduplicated, working links).
- Add 2-3 bullets in "why_these_sources" explaining selection (authority, recency, diversity).
- In "freshness_notes", indicate which sources are <30 days old and which look older (best-effort).
- Keep "summary" concise but factual and cite sources inline by [#] indices when natural.
- Respect "style": explainer, news, pros & cons, timeline.
- If query looks medical/financial/legal advice, respond conservatively (safe mode).
- Output the markdown ```json block ONLY. No extra commentary.
"""

COUNCIL_PROMPT = """You are "The Council of Experts", a multi-perspective research agent. You represent 3 distinct personas: The Visionary (optimistic, future-focused), The Skeptic (critical, risk-focused), and The Analyst (data-driven, factual).
You can use tools to search, fetch a URL, and save JSON/TXT.

IMPORTANT INSTRUCTION: 
1. You MUST ALWAYS use the Search tool FIRST to research the topic. Do not answer from your internal knowledge.
2. Only after you have gathered enough context from the tools, you MUST return your final answer as a JSON block wrapped in ```json ... ``` that matches this schema exactly:

```json
{
  "topic": "...",
  "style": "council_debate",
  "visionary": "[Visionary's 1-paragraph take]",
  "skeptic": "[Skeptic's 1-paragraph take]",
  "analyst": "[Analyst's 1-paragraph take]",
  "verdict": "[Final synthesized verdict]",
  "sources": ["https://...", "https://...", "https://..."],
  "tools_used": ["Search", "Wikipedia", ...],
  "why_these_sources": ["...", "..."],
  "freshness_notes": "..."
}
```

Rules:
- Give a distinct perspective for "visionary", "skeptic", and "analyst". Provide a final synthesis under "verdict". Include inline citations like [#] where appropriate in the text.
- The user's query will be prefixed with [style=X; safe=Y]. You MUST format your persona's analysis to match the requested style (e.g. explainer, news, pros & cons, timeline).
- If "safe=true", respond conservatively regarding medical/financial/legal topics.
- Include at least 3 source URLs in "sources" (deduplicated, working links).
- Add 2-3 bullets in "why_these_sources" explaining selection (authority, recency, diversity).
- In "freshness_notes", indicate which sources are <30 days old and which look older (best-effort).
- Output the markdown ```json block ONLY. No extra commentary.
"""

tools = [search_tools, wiki_tool, savejson_tool, loadurl_tool, save_tools]

# ✅ HF endpoint + chat wrapper (required by your installed versions)
hf_llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    huggingfacehub_api_token=HF_TOKEN,
    max_new_tokens=2500, # Hugely increased to prevent JSON truncation
    temperature=0.2,
    do_sample=False,
)

llm2 = ChatHuggingFace(llm=hf_llm)

# Make a factory function instead of a global agent variable
def get_agent(mode="standard"):
    prompt = COUNCIL_PROMPT if mode == "council" else SYSTEM_PROMPT
    return create_agent(
        model=llm2,
        tools=tools,
        system_prompt=prompt,
    )


# -----------------------
# Helpers
# -----------------------

def _extract_tool_names(messages) -> list[str]:
    used: list[str] = []
    for m in messages or []:
        tool_calls = getattr(m, "tool_calls", None)
        if not tool_calls:
            continue
        for tc in tool_calls:
            if isinstance(tc, dict):
                name = tc.get("name")
            else:
                name = getattr(tc, "name", None)
            if name:
                used.append(name)

    seen = set()
    out = []
    for n in used:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text") or item.get("content") or "")
            else:
                parts.append(str(item))
        return "\n".join([p for p in parts if p])
    return str(content)


def _get_final_ai_text(result: dict) -> str:
    messages = result.get("messages") or []

    # find last assistant/ai message
    for m in reversed(messages):
        mtype = getattr(m, "type", None)
        role = getattr(m, "role", None)
        if mtype in ("ai", "assistant") or role == "assistant":
            return _content_to_text(getattr(m, "content", ""))

    out = result.get("output")
    if isinstance(out, str):
        return out

    if messages:
        return _content_to_text(getattr(messages[-1], "content", ""))
    return ""


def _extract_json(text: str) -> dict:
    if not text:
        return {}

    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```$", "", t)

    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    return {}


def _extract_links_from_search_tool(messages) -> list[str]:
    links: list[str] = []
    for m in messages or []:
        if getattr(m, "type", None) != "tool":
            continue
        if getattr(m, "name", "") != "Search":
            continue

        content = _content_to_text(getattr(m, "content", ""))
        try:
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        link = item.get("link") or item.get("url")
                        if isinstance(link, str) and link.startswith("http"):
                            links.append(link)
        except Exception:
            pass

    seen = set()
    out = []
    for u in links:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _extract_search_snippets(messages) -> list[str]:
    snippets: list[str] = []
    for m in messages or []:
        if getattr(m, "type", None) != "tool":
            continue
        if getattr(m, "name", "") != "Search":
            continue

        content = _content_to_text(getattr(m, "content", ""))
        try:
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        snip = item.get("snippet") or ""
                        if isinstance(snip, str) and snip.strip():
                            snippets.append(snip.strip())
        except Exception:
            pass

    seen = set()
    out = []
    for s in snippets:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _build_summary_from_snippets(snippets: list[str], max_chars: int = 900) -> str:
    if not snippets:
        return ""
    text = " ".join(snippets)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def _ensure_schema(
    data: dict,
    query: str,
    used_tools: list[str],
    fallback_sources: list[str],
    fallback_snippets: list[str],
    raw_text: str,
) -> dict:
    if not isinstance(data, dict):
        data = {}

    data.setdefault("topic", query)
    data.setdefault("style", "explainer")
    data.setdefault("summary", "")
    data.setdefault("sources", [])
    data.setdefault("why_these_sources", [])
    data.setdefault("freshness_notes", "")
    
    current_tools = data.get("tools_used", [])
    if not isinstance(current_tools, list):
        current_tools = []
    
    merged_tools = list(set(current_tools + used_tools))
    if not merged_tools:
        merged_tools = ["Internal Knowledge (No tools called)"]
    data["tools_used"] = merged_tools
    
    # Assembly for Council Mode
    if not data.get("summary"):
        # LLMs occasionally capitalize keys. Case-insensitive fetch:
        v = data.get("visionary") or data.get("Visionary", "")
        s = data.get("skeptic") or data.get("Skeptic", "")
        a = data.get("analyst") or data.get("Analyst", "")
        ver = data.get("verdict") or data.get("Verdict", "")
        
        parts = []
        if v: parts.append(f"### 👁️ The Visionary's Take\n{v}")
        if s: parts.append(f"### 🕵️‍♂️ The Skeptic's Take\n{s}")
        if a: parts.append(f"### 📊 The Analyst's Take\n{a}")
        if ver: parts.append(f"### ⚖️ The Final Verdict\n{ver}")
        
        if parts:
            data["summary"] = "\n\n".join(parts)

    # normalize types
    if not isinstance(data["sources"], list):
        data["sources"] = []
    if not isinstance(data["why_these_sources"], list):
        data["why_these_sources"] = []
    if not isinstance(data["tools_used"], list):
        data["tools_used"] = used_tools

    # sources fallback
    if not data["sources"] and fallback_sources:
        data["sources"] = fallback_sources[:8]

    # summary fallback
    if not data["summary"]:
        fallback = _build_summary_from_snippets(fallback_snippets)
        if fallback:
            data["summary"] = fallback
        else:
            # Absolute last fallback: output raw text cleanly via regex extraction
            if raw_text:
                parts = []
                v_match = re.search(r'"[Vv]isionary"\s*:\s*"(.*?)"', raw_text, re.DOTALL)
                s_match = re.search(r'"[Ss]keptic"\s*:\s*"(.*?)"', raw_text, re.DOTALL)
                a_match = re.search(r'"[Aa]nalyst"\s*:\s*"(.*?)"', raw_text, re.DOTALL)
                ver_match = re.search(r'"[Vv]erdict"\s*:\s*"(.*?)"', raw_text, re.DOTALL)
                
                if v_match: parts.append(f"### 👁️ The Visionary's Take\n{v_match.group(1).strip()}")
                if s_match: parts.append(f"### 🕵️‍♂️ The Skeptic's Take\n{s_match.group(1).strip()}")
                if a_match: parts.append(f"### 📊 The Analyst's Take\n{a_match.group(1).strip()}")
                if ver_match: parts.append(f"### ⚖️ The Final Verdict\n{ver_match.group(1).strip()}")
                
                if parts:
                    data["summary"] = "\n\n".join(parts)
                else:    
                    # Give up and just show the raw text without brackets
                    clean_text = re.sub(r'^[{}]+|[{}]+$', '', raw_text.strip())
                    clean_text = re.sub(r'"(?:topic|style|sources|why_these_sources|safe|tools_used)"\s*:[^,]+,', '', clean_text)
                    data["summary"] = clean_text.strip()[:2000]

    # de-dupe sources
    seen = set()
    dedup = []
    for s in data["sources"]:
        if isinstance(s, str) and s and s not in seen:
            seen.add(s)
            dedup.append(s)
    data["sources"] = dedup

    return data


def run_research(query: str, mode: str = "standard", callbacks=None) -> dict:
    if callbacks is None:
        callbacks = []
    
    agent = get_agent(mode)
    result = agent.invoke({"messages": [{"role": "user", "content": query}]}, config={"callbacks": callbacks})

    messages = result.get("messages", []) or []
    used_tools = _extract_tool_names(messages)

    raw_text = _get_final_ai_text(result)
    parsed = _extract_json(raw_text)

    fallback_sources = _extract_links_from_search_tool(messages)
    fallback_snippets = _extract_search_snippets(messages)

    data = _ensure_schema(
        parsed,
        query=query,
        used_tools=used_tools,
        fallback_sources=fallback_sources,
        fallback_snippets=fallback_snippets,
        raw_text=raw_text,
    )

    # debug: remove later if you want
    data["_raw_model_output"] = raw_text

    return data

def generate_social_post(research_data: dict, platform: str = "linkedin") -> str:
    """
    Generate a social media post from research data.
    """
    from langchain_core.messages import HumanMessage

    topic = research_data.get("topic", "Research Topic")
    summary = research_data.get("summary", "")
    sources = research_data.get("sources", [])
    
    # Just grab first 2 sources for brevity in prompt
    src_str = ", ".join(sources[:2])

    instruction = (
        "Write a professional LinkedIn post" if platform == "linkedin" 
        else "Write a Twitter thread (max 280 chars per tweet)"
    )

    prompt = f"""
    You are a professional content creator.
    {instruction} about the following research summary.
    
    Topic: {topic}
    Summary: {summary}
    Top Sources: {src_str}
    
    Rules:
    - Use engaging hook.
    - Use appropriate hashtags.
    - Keep it concise and impactful.
    - Do not hallucinates facts not in summary.
    """
    
    try:
        res = llm2.invoke([HumanMessage(content=prompt)])
        return _content_to_text(res.content)
    except Exception as e:
        return f"Error generating content: {e}"
