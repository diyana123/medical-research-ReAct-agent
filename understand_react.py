# understand_react.py
# Read this file carefully before building the agent
# It explains the ReAct pattern in plain English

REACT_EXPLANATION = """
ReAct = Reason + Act

Without ReAct (bad agent):
  Goal: "Research metformin"
  Agent immediately calls search_papers("metformin")
  Gets results, gives answer
  → No reasoning, might miss important angles

With ReAct (good agent):
  Goal: "Research metformin"
  Agent THINKS: "I need to find:
    1. The mechanism of action
    2. Clinical evidence (RCTs)
    3. Side effects and safety"
  Agent ACTS: search_papers("metformin mechanism AMPK")
  Agent OBSERVES: "Found p001. Very relevant. Need details."
  Agent ACTS: get_paper_details("p001")
  Agent OBSERVES: "Strong RCT evidence. Key finding to save."
  Agent ACTS: save_finding("Metformin activates AMPK...", "high")
  Agent THINKS: "Do I have enough? Need clinical outcomes too."
  Agent ACTS: search_papers("metformin clinical trial HbA1c")
  Agent THINKS: "Now I have enough for a complete answer."
  Agent ANSWERS: "Based on research..."

How you get ReAct behaviour from Llama:
  You write a system prompt that tells it to:
  1. Think before acting
  2. Search multiple times with different queries
  3. Get details on important papers
  4. Save findings before answering
  5. Only answer when thoroughly researched
"""

print(REACT_EXPLANATION)

# The actual system prompt you will use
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

print("System prompt length:", len(REACT_SYSTEM), "characters")
print("\nThis prompt is what makes Llama behave like a ReAct agent")
print("The quality of your system prompt determines agent quality")