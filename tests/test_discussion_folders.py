import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_discussion_folders", ROOT / "scripts" / "build_discussion_folders.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_copies_match_their_sources():
    problems = _builder().stale()
    assert not problems, "run `python scripts/build_discussion_folders.py`:\n" + "\n".join(problems)


def test_every_manifest_source_and_symbol_exists():
    b = _builder()
    for _, entries in b.FOLDERS:
        for _, src, symbols in entries:
            assert (ROOT / src).exists(), src
            b.render(src, symbols)


def test_each_course_folder_has_its_guides():
    for folder in ("discussion_recommender", "discussion_selected_topics"):
        for name in ("README.md", "TEAM_SPLIT.md", "QUESTIONS.md"):
            assert (ROOT / folder / name).exists(), f"{folder}/{name}"
