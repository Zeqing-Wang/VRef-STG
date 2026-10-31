from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TimeLens"))

from training.vref.schema import NEGATIVE_ANSWER, score_completion


def test_positive_joint_reward():
    annotation = {
        "answer_type": "positive", "duration": 10.0,
        "span": [1.0, 3.0], "bbox_2d": [[0, 0, 100, 100], [100, 100, 200, 200]],
    }
    exact = '{"timestamp":["00:01.00","00:03.00"],"bbox_2d":[[0,0,100,100],[100,100,200,200]]}'
    assert score_completion(exact, annotation)["reward"] == 1.0
    shifted = '{"timestamp":["00:01.00","00:03.00"],"bbox_2d":[[0,0,100,100],[200,200,300,300]]}'
    assert score_completion(shifted, annotation)["reward"] == 0.85
    assert score_completion("invalid", annotation)["reward"] == 0.0


def test_negative_requires_canonical_answer():
    annotation = {"answer_type": "negative"}
    assert score_completion(NEGATIVE_ANSWER, annotation)["reward"] == 1.0
    assert score_completion("Target absent.", annotation)["reward"] == 0.0
