import json
import os
import re
import time
import psycopg2
from datetime import datetime

from env import load_project_env

load_project_env()

from database import PAPERS, search_papers, get_paper_details


def _clamp_int(val, default: int, lo: int, hi: int) -> int:
    try:
        if val is None:
            return default
        n = int(float(str(val).strip()))
        return max(lo, min(hi, n))
    except (TypeError, ValueError):
        return default


def _resolve_paper_id(inputs: dict) -> str | None:
    """LLMs often send pmid/pm/doi instead of paper_id (p001). Map to our corpus ids."""
    for key in ("paper_id", "paperId", "pmid", "pm", "id"):
        if key not in inputs:
            continue
        v = inputs[key]
        if v is None or v == "":
            continue
        s = str(v).strip()
        m = re.fullmatch(r"p\d+", s, re.I)
        if m:
            return m.group(0).lower()
    for key in ("pq", "doi"):
        v = inputs.get(key)
        if isinstance(v, str) and "10." in v:
            dv = v.strip()
            for paper in PAPERS:
                if paper.get("doi") == dv:
                    return paper["id"]
    for v in inputs.values():
        if not isinstance(v, str):
            continue
        s = v.strip()
        m = re.search(r"\bp\d+\b", s, re.I)
        if m:
            return m.group(0).lower()
        if "10." in s:
            for paper in PAPERS:
                if paper.get("doi") and paper["doi"] in s:
                    return paper["id"]
    return None

DB_URL = os.environ["DATABASE_URL"]

#track findings in memory (saved to DB )

findings = []

_tool_calls_schema_ready = False


def _ensure_tool_calls_table(conn) -> None:
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tool_calls (
            id SERIAL PRIMARY KEY,
            session_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            inputs TEXT NOT NULL,
            result TEXT NOT NULL,
            success BOOLEAN NOT NULL,
            duration_ms INTEGER NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """)


def log_tool_call(session_id: str, tool_name: str,
                  inputs: dict, result: str,
                  success: bool, duration_ms: int):
    """Log every tool call to PostgreSQL."""
    global _tool_calls_schema_ready
    try:
        conn = psycopg2.connect(DB_URL)
        if not _tool_calls_schema_ready:
            _ensure_tool_calls_table(conn)
            _tool_calls_schema_ready = True
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO tool_calls
            (session_id, tool_name, inputs, result, success, duration_ms)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (session_id, tool_name, json.dumps(inputs),
              result[:500], success, duration_ms))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"  [log warning: {e}]")

def execute_tool(tool_name: str, inputs: dict, session_id: str = "default") -> str:
    """Execute a tool and return the result as a string."""

    start = time.time()
    result = ""
    success = True

    print(f" -> Running: {tool_name} with inputs: {json.dumps(inputs)}")

    try :
        if tool_name == "search_papers":
            query = (inputs.get("query") or inputs.get("q") or "").strip()
            if not query:
                result = "search_papers requires a non-empty 'query' (or 'q')."
                success = False
            else:
                papers = search_papers(
                    query=query,
                    max_results=_clamp_int(inputs.get("max_results"), 2, 1, 50),
                )
                if not papers:
                    result = "No papers found matching the query."
                else:
                    result = json.dumps(papers, indent=2)

        elif tool_name == "get_paper_details":
            pid = _resolve_paper_id(inputs)
            if not pid:
                result = (
                    "get_paper_details requires paper_id like p001 from search results "
                    f"(got keys: {list(inputs.keys())}). Use the id field returned by search_papers."
                )
                success = False
            else:
                paper = get_paper_details(paper_id=pid)
                result = json.dumps(paper, indent=2)

        elif tool_name == "save_finding":
            text = inputs.get("finding", "").strip()
            if not text:
                result = "save_finding requires a non-empty 'finding' string."
                success = False
            else:
                imp = (inputs.get("importance") or "medium").lower()
                if imp not in ("high", "medium", "low"):
                    imp = "medium"
                finding_entry = {
                    "finding": text,
                    "importance": imp,
                    "paper_id": _resolve_paper_id(inputs) or inputs.get("paper_id") or "unknown",
                    "saved_at": datetime.now().isoformat(),
                }
                findings.append(finding_entry)
                result = f"Finding saved: {text}"
        else:
            result = f"Unknown tool: {tool_name}"
            success = False
    except Exception as e:
        result = f"Tool error ({tool_name}): {e}"
        success = False

    duration_ms = int((time.time() - start) * 1000)

    log_tool_call(session_id,tool_name,inputs,result,success,duration_ms)

    print(f" <- Result: {result[:80]} {'...' if len(result) > 80 else ''}")
    print(f" <- Duration: {duration_ms}ms")

    return result

def get_findings() -> list:
    """Return all saved findings."""
    return findings

def clear_findings():
    """Clear all saved findings."""
    findings.clear()






