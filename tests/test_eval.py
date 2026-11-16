from app.config import Settings
from eval.evaluate import run


def test_benchmark_quality_gate():
    report = run(Settings())
    assert report["hit_rate@k"] >= 0.85
    assert report["faithfulness"] >= 0.75
