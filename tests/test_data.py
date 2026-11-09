import pandas as pd
import pytest

from deepfake.config import load_config
from deepfake.data.lists import parse_source_path, read_manipulated, read_splits
from deepfake.data.manifest import build_manifest


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def manifest(cfg):
    return build_manifest(cfg)


def test_splits_cover_every_fake_once(cfg):
    splits = read_splits(cfg["paths"]["lists_dir"])
    assert len(splits) == 1000
    names = {r["name"] for r in read_manipulated(cfg["paths"]["lists_dir"])}
    assert names == set(splits)


def test_distortion_meta_attached(cfg):
    recs = {r["rel_path"]: r for r in read_manipulated(cfg["paths"]["lists_dir"])}
    r = recs["manipulated_videos/end_to_end_mix_2_distortions/000_M101.mp4"]
    assert r["distortions"] == "CS:3;VC:5" and r["n_distortions"] == 2 and r["max_distortion_level"] == 5
    assert recs["manipulated_videos/end_to_end/000_M101.mp4"]["n_distortions"] == 0


def test_parse_source_path_layouts():
    assert parse_source_path("source_videos/M004/light_left/neutral/camera_left/x.mp4") == {
        "actor": "M004", "light": "light_left", "expression": "neutral", "camera": "camera_left"}
    assert parse_source_path("source_videos/M004/BlendShape/camera_down/x.mp4")["light"] is None
    assert parse_source_path("source_videos/M104/BlendShape_extra/light_down/camera_up/x.mp4")["light"] == "light_down"


def test_manifest_ids_unique_and_labels(manifest):
    assert manifest["video_id"].is_unique
    assert set(manifest.loc[manifest["variant"].isin(["ffpp_original", "source"]), "label"]) == {0}
    assert set(manifest.loc[manifest["dataset"].eq("deeperforensics") & manifest["variant"].ne("source"), "label"]) == {1}


def test_no_identity_leak_across_splits(manifest):
    """Actors and FF++ targets must each live in exactly one split."""
    for col in ("actor", "target_id"):
        per = manifest.dropna(subset=[col]).groupby(col)["split"].nunique()
        assert (per == 1).all(), per[per > 1]


def test_every_actor_has_real_videos(manifest):
    fake_actors = set(manifest.loc[manifest["label"] == 1, "actor"])
    real_actors = set(manifest.loc[manifest["variant"] == "source", "actor"])
    assert fake_actors == real_actors


def test_source_sampling_is_diverse_and_deterministic(cfg, manifest):
    src = manifest[manifest["variant"] == "source"]
    assert src.groupby("actor").size().max() == cfg["manifest"]["real_sources"]["source_videos"]["max_per_actor"]
    m004 = src[src["actor"] == "M004"]
    assert m004["light"].nunique() >= 8 and m004["camera"].nunique() == 7
    again = build_manifest(cfg)
    pd.testing.assert_series_equal(again["video_id"], manifest["video_id"])
