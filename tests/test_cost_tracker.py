from utils.cost_tracker import CostTracker


def test_cost_tracker_records_usage():
    tracker = CostTracker()
    tracker.record(provider="openai", model="gpt-4o-mini", prompt_tokens=1000, completion_tokens=500)

    summary = tracker.summary()
    assert summary["calls"] == 1
    assert summary["total_tokens"] == 1500
    assert summary["total_cost_usd"] > 0


def test_cost_tracker_foundry_no_cost():
    tracker = CostTracker()
    tracker.record(provider="foundry", model="local-model", prompt_tokens=200, completion_tokens=100)

    summary = tracker.summary()
    assert summary["total_tokens"] == 300
    assert summary["total_cost_usd"] == 0
