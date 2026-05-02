# agent_llama.py
# MedicalResearchAgent using Llama (free, runs locally)
# Week 11: proper class structure, ReAct pattern,
#          PostgreSQL logging, error handling

import json
import os
import time
from datetime import datetime

from env import load_project_env

load_project_env()

from openai import OpenAI
import psycopg2
from database import search_papers, get_paper_details

# ── Llama client ──────────────────────────────────────────────
client = OpenAI(
    base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.environ.get("OLLAMA_API_KEY", "ollama"),
)

DB_URL = os.environ["DATABASE_URL"]

# ── Tool definitions (OpenAI format for Llama) ────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_papers",
            "description": """Search the medical research database.
            Returns papers matching the query.
            Use this FIRST and use it MULTIPLE TIMES
            with different queries to find all relevant research.
            Be specific — 'metformin AMPK mechanism' is better
            than just 'metformin'.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Specific medical topic to search"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max papers to return, default 3",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_paper_details",
            "description": """Get complete details of a specific paper
            including methodology, sample size, evidence grade,
            and full conclusions.
            Use this on papers that look highly relevant
            after searching.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "Paper ID from search (e.g. p001)"
                    }
                },
                "required": ["paper_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_finding",
            "description": """Save an important research finding.
            Use this for every significant discovery.
            High = strong evidence directly answering the question.
            Medium = relevant supporting evidence.
            Low = useful background context.
            ALWAYS save at least one finding before answering.""",
            "parameters": {
                "type": "object",
                "properties": {
                    "finding": {
                        "type": "string",
                        "description": "Key finding in 1-2 sentences"
                    },
                    "importance": {
                        "type": "string",
                        "enum": ["high", "medium", "low"]
                    },
                    "paper_id": {
                        "type": "string",
                        "description": "Paper ID this came from"
                    }
                },
                "required": ["finding", "importance"]
            }
        }
    }
]

# ── ReAct system prompt ───────────────────────────────────────
REACT_SYSTEM = """You are a thorough medical research agent.

For every research goal follow this exact process:
1. THINK about what specific aspects you need to research
2. SEARCH for papers using specific targeted queries
3. READ the results and identify the most relevant papers
4. GET DETAILS on the most relevant papers
5. SAVE every important finding before moving on
6. SEARCH again with different queries if needed
7. ANSWER only after you have searched at least twice and saved findings

Rules you must follow:
- Always call search_papers at least twice with different queries
- Always call get_paper_details on at least one paper
- Always call save_finding before giving your final answer
- Never guess or make up information
- Cite specific paper titles in your final answer"""


class MedicalResearchAgentLlama:
    """
    Production-ready medical research agent using Llama.
    Autonomously searches, reads, and synthesises research.
    Logs every run and finding to PostgreSQL.
    """

    def __init__(self, model: str = "llama3.2",
                 max_iterations: int = 10):
        self.model     = model
        self.max_iter  = max_iterations
        self._findings = []

    # ── Database helpers ──────────────────────────────────────

    def _save_run(self, session_id, goal, answer,
                  iterations, tool_call_count,
                  tokens, duration_ms, success):
        """Save completed agent run to PostgreSQL."""
        try:
            conn = psycopg2.connect(DB_URL)
            cur  = conn.cursor()
            cur.execute("""
                INSERT INTO agent_runs
                (session_id, goal, answer, iterations,
                 tool_calls, tokens_used, duration_ms,
                 model, success)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (session_id, goal, answer, iterations,
                  tool_call_count, tokens, duration_ms,
                  self.model, success))
            conn.commit()
            conn.close()
            print(f"  [DB] Run saved for session {session_id}")
        except Exception as e:
            print(f"  [DB warning] Could not save run: {e}")

    def _save_finding_to_db(self, session_id, finding,
                             importance, paper_id=""):
        """Save a finding to PostgreSQL."""
        try:
            conn = psycopg2.connect(DB_URL)
            cur  = conn.cursor()
            cur.execute("""
                INSERT INTO agent_findings
                (session_id, finding, importance, paper_id)
                VALUES (%s,%s,%s,%s)
            """, (session_id, finding, importance, paper_id))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"  [DB warning] Could not save finding: {e}")

    # ── Tool execution ────────────────────────────────────────

    def _execute_tool(self, name: str, inputs: dict,
                      session_id: str) -> str:
        """Run a tool and return result as string."""
        start = time.time()

        print(f"  → Tool: {name}")
        print(f"    Inputs: {json.dumps(inputs)[:100]}")

        try:
            if name == "search_papers":
                results = search_papers(
                    query=inputs["query"],
                    max_results=inputs.get("max_results", 3)
                )
                if not results:
                    result = "No papers found for this query."
                else:
                    result = json.dumps(results, indent=2)

            elif name == "get_paper_details":
                paper  = get_paper_details(inputs["paper_id"])
                result = json.dumps(paper, indent=2)

            elif name == "save_finding":
                finding    = inputs["finding"]
                importance = inputs["importance"]
                paper_id   = inputs.get("paper_id", "")

                # Save to memory
                self._findings.append({
                    "finding":    finding,
                    "importance": importance,
                    "paper_id":   paper_id
                })

                # Save to PostgreSQL
                self._save_finding_to_db(
                    session_id, finding,
                    importance, paper_id
                )

                result = (f"Finding saved with {importance} importance."
                          f" Total findings: {len(self._findings)}")

            else:
                result = f"Unknown tool: {name}"

        except Exception as e:
            result = f"Tool error: {str(e)}"
            print(f"  ✗ Tool failed: {e}")

        ms = int((time.time() - start) * 1000)
        print(f"  ← Result: {result[:80]}"
              f"{'...' if len(result) > 80 else ''}")
        print(f"  ← Time: {ms}ms")

        return result

    # ── Main run loop ─────────────────────────────────────────

    def run(self, goal: str,
            session_id: str = None) -> dict:
        """
        Run the agent to completion.

        The loop:
        1. Send messages to Llama
        2. If Llama wants tools → run them → send results back
        3. If Llama is done → return final answer
        4. Repeat up to max_iterations times
        """
        if not session_id:
            session_id = f"llama_{int(time.time())}"

        # Reset findings for this run
        self._findings = []

        start        = time.time()
        tool_calls   = 0
        total_tokens = 0
        success      = True

        print(f"\n{'='*60}")
        print(f"[LLAMA AGENT]")
        print(f"Goal:    {goal[:70]}")
        print(f"Session: {session_id}")
        print(f"Model:   {self.model}")
        print("=" * 60)

        # Start conversation
        messages = [
            {
                "role":    "system",
                "content": REACT_SYSTEM
            },
            {
                "role":    "user",
                "content": goal
            }
        ]

        for iteration in range(self.max_iter):
            print(f"\n--- Iteration {iteration + 1}"
                  f"/{self.max_iter} ---")

            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS,
                    tool_choice="auto"
                )
            except Exception as e:
                print(f"  Llama API error: {e}")
                print("  Is ollama serve running?")
                success = False
                break

            msg    = response.choices[0]
            finish = msg.finish_reason
            tokens = response.usage.total_tokens if response.usage \
                     else 0
            total_tokens += tokens

            print(f"Finish reason: {finish} | Tokens: {tokens}")

            # ── Llama is done ─────────────────────────────────
            if finish == "stop":
                answer      = msg.message.content or ""
                duration_ms = int((time.time() - start) * 1000)

                self._save_run(
                    session_id, goal, answer,
                    iteration + 1, tool_calls,
                    total_tokens, duration_ms, success
                )

                print(f"\n✅ Completed in {iteration + 1}"
                      f" iteration(s)")
                print(f"   Tool calls: {tool_calls}")
                print(f"   Findings:   {len(self._findings)}")
                print(f"   Tokens:     {total_tokens}")
                print(f"   Duration:   {duration_ms}ms")

                return {
                    "session_id":  session_id,
                    "goal":        goal,
                    "answer":      answer,
                    "findings":    list(self._findings),
                    "iterations":  iteration + 1,
                    "tool_calls":  tool_calls,
                    "tokens":      total_tokens,
                    "duration_ms": duration_ms,
                    "success":     success,
                    "model":       self.model
                }

            # ── Llama wants tools ─────────────────────────────
            if finish == "tool_calls" and msg.message.tool_calls:

                # Add Llama's response to history
                messages.append({
                    "role":    "assistant",
                    "content": msg.message.content or "",
                    "tool_calls": [
                        {
                            "id":   tc.id,
                            "type": "function",
                            "function": {
                                "name":      tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in msg.message.tool_calls
                    ]
                })

                # Execute each tool Llama requested
                for tc in msg.message.tool_calls:
                    tool_calls += 1

                    try:
                        inputs = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        inputs = {}
                        print(f"  Warning: could not parse"
                              f" tool inputs: {tc.function.arguments}")

                    result = self._execute_tool(
                        name=tc.function.name,
                        inputs=inputs,
                        session_id=session_id
                    )

                    # Send result back to Llama
                    # Note: Llama uses "tool" role
                    # Claude uses "user" role with tool_result type
                    # This is a key structural difference
                    messages.append({
                        "role":         "tool",
                        "tool_call_id": tc.id,
                        "content":      result
                    })

            else:
                # Llama stopped for an unexpected reason
                print(f"  Unexpected finish reason: {finish}")
                print(f"  Content: {msg.message.content[:200]}")
                # Try to extract answer anyway
                if msg.message.content:
                    answer      = msg.message.content
                    duration_ms = int((time.time() - start) * 1000)
                    self._save_run(
                        session_id, goal, answer,
                        iteration + 1, tool_calls,
                        total_tokens, duration_ms, True
                    )
                    return {
                        "session_id":  session_id,
                        "goal":        goal,
                        "answer":      answer,
                        "findings":    list(self._findings),
                        "iterations":  iteration + 1,
                        "tool_calls":  tool_calls,
                        "tokens":      total_tokens,
                        "duration_ms": duration_ms,
                        "success":     True,
                        "model":       self.model
                    }

        # Max iterations reached
        duration_ms = int((time.time() - start) * 1000)
        self._save_run(
            session_id, goal,
            "Max iterations reached",
            self.max_iter, tool_calls,
            total_tokens, duration_ms, False
        )

        return {
            "session_id":  session_id,
            "goal":        goal,
            "answer":      "Max iterations reached without answer.",
            "findings":    list(self._findings),
            "iterations":  self.max_iter,
            "tool_calls":  tool_calls,
            "tokens":      total_tokens,
            "duration_ms": duration_ms,
            "success":     False,
            "model":       self.model
        }