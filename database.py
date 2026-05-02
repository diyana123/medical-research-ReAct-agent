PAPERS = [
    {
        "id": "p001",
        "title": "Metformin activates AMPK to reduce hepatic glucose output",
        "year": 2023,
        "journal": "Nature Aging",
        "authors": ["Smith J", "Kumar A", "Lee B"],
        "summary": "Metformin activates AMP-activated protein kinase in liver cells, reducing glucose production by 40% in RCT of 320 patients.",
        "sample_size": 320,
        "study_type": "RCT",
        "doi": "10.1038/s43587-023-001"
    },
    {
        "id": "p002",
        "title": "GLP-1 receptor agonists suppress appetite via hypothalamic pathways",
        "year": 2022,
        "journal": "New England Journal of Medicine",
        "authors": ["Johnson M", "Park S"],
        "summary": "GLP-1 receptor agonists reduce body weight 8-15% through central appetite suppression and delayed gastric emptying in 1200-patient trial.",
        "sample_size": 1200,
        "study_type": "RCT",
        "doi": "10.1056/NEJMoa2022001"
    },
    {
        "id": "p003",
        "title": "SGLT2 inhibitors reduce heart failure hospitalisation by 30%",
        "year": 2023,
        "journal": "The Lancet",
        "authors": ["Williams R", "Chen X", "Patel K"],
        "summary": "SGLT2 inhibitors significantly reduce cardiovascular events and heart failure hospitalisation independent of glucose lowering effects.",
        "sample_size": 4500,
        "study_type": "RCT",
        "doi": "10.1016/S0140-6736(23)001"
    },
    {
        "id": "p004",
        "title": "Bariatric surgery achieves T2DM remission in 70% of patients",
        "year": 2021,
        "journal": "JAMA",
        "authors": ["Brown D", "Garcia M"],
        "summary": "Gastric bypass surgery leads to complete diabetes remission in 70% of patients at 5-year follow-up, outperforming all medication approaches.",
        "sample_size": 1000,
        "study_type": "Cohort",
        "doi": "10.1001/jama.2021.001"
    },
    {
        "id": "p005",
        "title": "Insulin resistance and NAFLD bidirectional relationship",
        "year": 2022,
        "journal": "Cell Metabolism",
        "authors": ["Anderson T", "Liu Y"],
        "summary": "Hepatic insulin resistance both causes and is worsened by non-alcoholic fatty liver disease, creating a harmful feedback cycle.",
        "sample_size": 0,
        "study_type": "Review",
        "doi": "10.1016/j.cmet.2022.001"
    }
]

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "at", "by",
    "with", "about", "what", "does", "do", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "say", "says", "research", "tell",
    "me", "how", "why", "when", "which", "who", "from", "this", "that", "it",
    "any", "some", "can", "could", "would", "will",
})


def _query_tokens(query: str) -> list[str]:
    return [w for w in query.lower().split() if w not in _STOPWORDS and len(w) > 1]


def _paper_relevance(paper: dict, tokens: list[str]) -> tuple[int, int]:
    """Score paper for ranking: title hits weighted higher than summary-only hits."""
    title = paper["title"].lower()
    searchable = f"{paper['title']} {paper['summary']}".lower()
    score = 0
    title_hits = 0
    for t in tokens:
        if t in title:
            score += 3
            title_hits += 1
        elif t in searchable:
            score += 1
    return score, title_hits


def search_papers(query: str, max_results: int = 3) -> list:
    """Search papers by keyword matching; rank by relevance (title matches matter more)."""
    try:
        max_results = int(max_results)
    except (TypeError, ValueError):
        max_results = 3
    max_results = max(1, min(max_results, 50))

    tokens = _query_tokens(query)
    if not tokens:
        tokens = [w for w in query.lower().split() if len(w) > 1]

    results: list[tuple[tuple[int, int], dict]] = []
    for paper in PAPERS:
        score, title_hits = _paper_relevance(paper, tokens)
        if score > 0:
            results.append(((score, title_hits), paper))

    results.sort(key=lambda x: x[0], reverse=True)
    if not results:
        return []
    best_score = results[0][0][0]
    # Drop hits far below the best match so generic words (e.g. "diabetes") alone
    # do not surface unrelated papers next to a strong title match.
    kept = [(k, p) for k, p in results if k[0] >= best_score - 1][:max_results]
    return [p for _, p in kept]


def get_paper_details(paper_id: str) -> dict:
    """Get a specific paper by ID"""
    for paper in PAPERS : 
        if paper['id'] == paper_id:
            return {
                **paper,
                "methodology": f"A {paper['study_type']} study with {paper['sample_size']} participants. Published in {paper['journal']} in {paper['year']}.",
                "evidence_grade" : "A" if paper['study_type'] in ["RCT" , "Meta-analysis"] else "B",
                "full_abstract" : f"Extended abstaract for {paper['title']}. {paper['summary']} Further analysis showed consistent results across subgroups"
            }
    return {"error": f"Paper with ID {paper_id} not found"}     

#test the database
if __name__ == "__main__":
    print("===Search : metformin diabetes ===")
    results = search_papers("metformin diabetes")
    for r in results :
        print(f" [{r['id']}] {r['title']} ({r['year']})")

    print("\n===Get paper details : p002 ===")
    import json
    paper = get_paper_details("p002")
    print(json.dumps(paper,indent=2))