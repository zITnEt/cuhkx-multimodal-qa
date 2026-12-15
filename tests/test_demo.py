from cuhkx.demo import action_example, emotion_example


def test_documented_examples():
    assert action_example() == ("open door", "open door + sit down", 240)
    result = emotion_example()
    assert result["prediction"] == 1
    assert round(result["adjusted_probs"][1], 4) == 0.5514
