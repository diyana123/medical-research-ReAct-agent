# test_agent.py
# Test the Llama agent with 3 goals of increasing complexity
# Watch how iterations and tool calls grow with complexity

import json
from agent import MedicalResearchAgentLlama

agent = MedicalResearchAgentLlama(
    model="llama3.2",
    max_iterations=10
)

# ── Goal 1: Simple ────────────────────────────────────────────
# What to expect:
# - 2-4 iterations
# - 2-3 tool calls
# - 1 finding saved
print("\n" + "█"*60)
print("GOAL 1 — Simple (low complexity)")
print("█"*60)

result1 = agent.run(
    goal="What is metformin and what is its primary mechanism of action?",
    session_id="llama_simple_001"
)

print("\n📋 ANSWER:")
print(result1["answer"])
print(f"\n📊 STATS:")
print(f"   Iterations: {result1['iterations']}")
print(f"   Tool calls: {result1['tool_calls']}")
print(f"   Findings:   {len(result1['findings'])}")
print(f"   Duration:   {result1['duration_ms']}ms")

# ── Goal 2: Medium ────────────────────────────────────────────
# What to expect:
# - 4-6 iterations
# - 4-6 tool calls
# - 2-3 findings saved
print("\n" + "█"*60)
print("GOAL 2 — Medium (comparison question)")
print("█"*60)

result2 = agent.run(
    goal="Compare GLP-1 receptor agonists versus SGLT2 inhibitors for type 2 diabetes. Which has stronger clinical evidence?",
    session_id="llama_medium_001"
)

print("\n📋 ANSWER:")
print(result2["answer"])
print(f"\n📊 STATS:")
print(f"   Iterations: {result2['iterations']}")
print(f"   Tool calls: {result2['tool_calls']}")
print(f"   Findings:   {len(result2['findings'])}")
print(f"   Duration:   {result2['duration_ms']}ms")

# ── Goal 3: Complex ───────────────────────────────────────────
# What to expect:
# - 6-10 iterations
# - 6-8 tool calls
# - 3-4 findings saved
print("\n" + "█"*60)
print("GOAL 3 — Complex (multi-angle research)")
print("█"*60)

result3 = agent.run(
    goal="Give me a comprehensive overview of non-medication approaches to type 2 diabetes remission. Cover surgical, dietary, and lifestyle interventions. Include evidence quality for each.",
    session_id="llama_complex_001"
)

print("\n📋 ANSWER:")
print(result3["answer"])
print(f"\n📊 STATS:")
print(f"   Iterations: {result3['iterations']}")
print(f"   Tool calls: {result3['tool_calls']}")
print(f"   Findings:   {len(result3['findings'])}")
print(f"   Duration:   {result3['duration_ms']}ms")

# ── Final summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("WEEK 11 SUMMARY — ALL 3 GOALS")
print("="*60)

results = [result1, result2, result3]
labels  = ["Simple", "Medium", "Complex"]

print(f"\n{'Goal':<12} {'Iterations':<12} {'Tool calls':<12} "
      f"{'Findings':<10} {'Duration'}")
print("-" * 60)

for label, r in zip(labels, results):
    print(f"{label:<12} {r['iterations']:<12} {r['tool_calls']:<12} "
          f"{len(r['findings']):<10} {r['duration_ms']}ms")

print("\n--- TOP FINDINGS ACROSS ALL GOALS ---")
all_findings = []
for r in results:
    all_findings.extend(r["findings"])

high   = [f for f in all_findings if f["importance"] == "high"]
medium = [f for f in all_findings if f["importance"] == "medium"]
low    = [f for f in all_findings if f["importance"] == "low"]

print(f"\nHigh importance ({len(high)}):")
for f in high:
    print(f"  • {f['finding'][:70]}")

print(f"\nMedium importance ({len(medium)}):")
for f in medium:
    print(f"  • {f['finding'][:70]}")

# Save everything
with open("week11_results.json", "w") as f:
    json.dump({
        "model":   "llama3.2",
        "results": results,
        "summary": {
            "total_tool_calls":   sum(r["tool_calls"] for r in results),
            "total_findings":     len(all_findings),
            "total_iterations":   sum(r["iterations"] for r in results),
            "total_duration_ms":  sum(r["duration_ms"] for r in results),
            "high_findings":      len(high),
            "medium_findings":    len(medium),
            "low_findings":       len(low)
        }
    }, f, indent=2)

print("\n✅ Saved to week11_results.json")