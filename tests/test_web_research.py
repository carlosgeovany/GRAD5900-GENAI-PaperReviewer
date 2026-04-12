from utils.web_research import (
    _query_openalex,
    classify_novelty_risk,
    extract_claim_candidates,
    extract_reference_candidates,
)


def test_classify_novelty_risk_thresholds():
    assert classify_novelty_risk(0.95) == "high-overlap-risk"
    assert classify_novelty_risk(0.80) == "adaptation-likely"
    assert classify_novelty_risk(0.40) == "likely-novel"


def test_extract_claim_candidates_detects_high_confidence_claims():
    text = (
        "We propose a novel framework that significantly improves recall over prior baselines. "
        "Our method is robust across domains and outperforms existing systems by 12 percent. "
        "The rest of this paragraph is generic project information."
    )
    claims = extract_claim_candidates(text, max_claims=3)
    assert len(claims) >= 1
    assert any("novel framework" in claim.lower() for claim in claims)


def test_extract_reference_candidates_from_references_section():
    text = (
        "Introduction text.\n"
        "References\n"
        "[1] Smith, J. (2022). Foundations of Hybrid Retrieval. Journal of AI Research.\n"
        "[2] Doe, A. (2021). Reliable Evaluation Pipelines. Transactions on NLP.\n"
    )
    refs = extract_reference_candidates(text, max_refs=5)
    assert len(refs) == 2
    assert "Smith" in refs[0]


def test_query_openalex_handles_null_primary_location(monkeypatch):
    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [
                    {
                        "title": "A Robust Framework for Retrieval",
                        "publication_year": 2024,
                        "primary_location": None,
                        "id": "https://openalex.org/W123",
                    }
                ]
            }

    def fake_get(*_args, **_kwargs):
        return DummyResponse()

    monkeypatch.setattr("utils.web_research.requests.get", fake_get)
    rows = _query_openalex("robust retrieval")
    assert len(rows) == 1
    assert rows[0]["journal"] == ""
