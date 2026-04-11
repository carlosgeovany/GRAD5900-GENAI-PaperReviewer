from utils.journal_scraper import filter_requirements_with_foundry


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    def __init__(self, content: str) -> None:
        self._content = content

    def invoke(self, _prompt: str):
        return _FakeResponse(self._content)


def test_filter_requirements_with_foundry_uses_llm_json():
    raw_items = [
        "Final Manuscript Preparation Guidelines for Journal X",
        "Formatting Requirements",
        "Use 12-point Times New Roman font throughout the manuscript.",
        "Include a structured abstract of no more than 250 words.",
    ]
    llm = _FakeLLM(
        '[\n'
        '  "Formatting Requirements",\n'
        '  "Use 12-point Times New Roman font throughout the manuscript.",\n'
        '  "Include a structured abstract of no more than 250 words."\n'
        "]"
    )

    filtered = filter_requirements_with_foundry(raw_items, llm=llm, max_items=10)

    assert "Formatting Requirements" not in filtered
    assert "Use 12-point Times New Roman font throughout the manuscript." in filtered
    assert "Include a structured abstract of no more than 250 words." in filtered


def test_filter_requirements_with_foundry_falls_back_without_llm():
    raw_items = [
        "Final Manuscript Preparation Guidelines for Journal X",
        "Formatting Requirements",
        "All margins should be 1 inch.",
        "Submit your manuscript as a single Word file.",
    ]

    filtered = filter_requirements_with_foundry(raw_items, llm=None, max_items=10)

    assert "All margins should be 1 inch." in filtered
    assert "Submit your manuscript as a single Word file." in filtered
    assert "Formatting Requirements" not in filtered
