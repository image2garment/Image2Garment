"""Check of the published evaluation settings."""
from evaluation.config import load_config


def test_config():
    config = load_config()
    settings = {k: (v["fps"], v["total_frames"], v["start"], v["end"]) for k, v in config["sequences"].items()}
    assert settings == {"jumping_jack": (24, 175, 42, 174), "joyful_jump": (30, 134, 42, 120), "hit_reaction": (30, 121, 42, 120)}
    assert config["metrics"]["chamfer"]["num_points"] == 10_000
    assert config["metrics"]["iou"]["voxel_size"] == 0.01
    assert len(config["metrics"]["nmae"]["ranges"]) == 18
