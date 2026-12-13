from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RECOMMENDER_DIR = ROOT / "discussion_recommender" / "code"
TOPICS_DIR = ROOT / "discussion_selected_topics" / "code"

MODELS = "masaar/recsys/models.py"

RECOMMENDER = [
    ("part1_data_loading.py", "masaar/recsys/data.py", None),
    ("part1_skills_lexicon.py", "masaar/recsys/skills.py", None),
    ("part1_user_profile.py", "masaar/recsys/profile.py", None),
    ("part1_synthetic_catalogue.py", "masaar/recsys/seed_jobs.py", None),
    ("part2_catalog_and_fit_functions.py", "masaar/recsys/base.py", None),
    ("part2_content_and_knowledge_based.py", MODELS,
     ["_prof_vector", "ContentRecommender", "CoverageRecommender", "KnowledgeBasedRecommender"]),
    ("part3_apriori_association_rules.py", MODELS, ["apriori", "association_rules", "SkillRules", "AprioriRecommender"]),
    ("part3_kmeans_job_families.py", MODELS, ["JobClusters", "ClusterRecommender"]),
    ("part4_popularity_cf_svd.py", MODELS,
     ["PopularityRecommender", "Interactions", "_liked_vector", "ItemCF", "UserCF", "SVDRecommender"]),
    ("part5_hybrid_and_mmr.py", MODELS,
     ["DEFAULT_WEIGHTS", "COLD_WEIGHTS", "WEIGHTS_FILE", "default_weights", "blend", "mmr_order", "HybridRecommender"]),
    ("part5_closed_loop.py", "masaar/recsys/loop.py", None),
    ("part5_link_to_interviewer.py", "masaar/engine/adaptive.py", ["FOCUS_BONUS", "candidate_logits"]),
    ("part5_link_from_career_hub.py", "masaar/career_ui.py", ["_models", "current_profile", "_start_interview", "_apply"]),
    ("part6_evaluation_benchmark.py", "masaar/recsys/evaluate.py",
     ["Persona", "make_persona", "write_cv", "observed_level", "relevance", "simulate_interactions", "simulate_interview",
      "ranking_metrics", "rank", "bootstrap_ci", "paired_diff", "Bench"]),
]

TOPICS = [
    ("part1_pipeline_interview_loop.py", "masaar/engine/interview.py", None),
    ("part1_pipeline_toolkit.py", "masaar/engine/toolkit.py", None),
    ("part1_prompts_zero_few_shot.py", "masaar/engine/prompts.py", None),
    ("part1_llm_provider_with_fallback.py", "masaar/engine/providers.py", None),
    ("part1_rubric_grader.py", "masaar/engine/evaluator.py",
     ["WEIGHTS", "match_concepts", "Signals", "extract_signals", "rubric_from_features", "overall_score", "evaluate"]),
    ("part1_lab8_grader_vs_humans.py", "masaar/grader_eval.py", None),
    ("part2_bpe_tokenizer.py", "masaar/nn/tokenizer.py", None),
    ("part2_word2vec_skipgram.py", "masaar/nn/word2vec.py", None),
    ("part2_sentence_embeddings.py", "masaar/engine/embeddings.py", None),
    ("part2_rnn_lstm_gru.py", "masaar/nn/rnn.py", None),
    ("part3_transformer_from_scratch.py", "masaar/nn/transformer.py", None),
    ("part3_train_topic_classifier.py", "masaar/training.py", ["_augment", "classifier_dataset", "train_classifier"]),
    ("part3_lora.py", "masaar/nn/lora.py", None),
    ("part3_lora_demo.py", "masaar/nn/lora_demo.py", None),
    ("part4_decoding_greedy_topk_topp_beam.py", "masaar/nn/decoding.py", None),
    ("part4_adaptive_interview_self_consistency.py", "masaar/engine/adaptive.py", None),
    ("part4_pretrain_tiny_lm.py", "masaar/nn/lm.py", None),
    ("part5_mixture_of_experts.py", "masaar/nn/moe.py", None),
    ("part5_kv_cache_gqa_int8_pruning.py", "masaar/nn/inference.py", None),
    ("part5_train_moe_distillation.py", "masaar/training.py", ["synthetic_answers", "moe_dataset", "train_moe"]),
    ("part5_lab5_training_optimisations.py", "masaar/nn/training_opts.py", None),
    ("common_how_it_works_page.py", "app.py", ["stage", "kv", "seq_probs", "page_hood"]),
]

FOLDERS = [(RECOMMENDER_DIR, RECOMMENDER), (TOPICS_DIR, TOPICS)]

def _symbol_nodes(tree: ast.Module, names: list[str], src: str) -> list[ast.AST]:
    found: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.setdefault(node.name, node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    found.setdefault(t.id, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.setdefault(node.target.id, node)
    missing = [n for n in names if n not in found]
    if missing:
        raise KeyError(f"{src}: not found: {', '.join(missing)}")
    return [found[n] for n in names]


def _segment(lines: list[str], node: ast.AST) -> str:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    i = start - 1
    return "\n".join(lines[i:node.end_lineno]).rstrip()


def render(src: str, symbols: list[str] | None) -> str:
    text = (ROOT / src).read_text(encoding="utf-8")
    if symbols is None:
        body = text
    else:
        lines = text.splitlines()
        nodes = _symbol_nodes(ast.parse(text), symbols, src)
        body = "\n\n\n".join(_segment(lines, n) for n in nodes) + "\n"
    return body


def expected() -> dict[Path, str]:
    out: dict[Path, str] = {}
    for folder, entries in FOLDERS:
        names = [e[0] for e in entries]
        assert len(names) == len(set(names)), f"duplicate copy name in {folder}"
        for name, src, symbols in entries:
            out[folder / name] = render(src, symbols)
    return out


def stale() -> list[str]:
    want = expected()
    problems = []
    for path, text in want.items():
        if not path.exists():
            problems.append(f"missing: {path.relative_to(ROOT)}")
        elif path.read_text(encoding="utf-8") != text:
            problems.append(f"out of date: {path.relative_to(ROOT)}")
    for folder, _ in FOLDERS:
        if folder.exists():
            for p in sorted(folder.glob("*.py")):
                if p not in want:
                    problems.append(f"not in manifest: {p.relative_to(ROOT)}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report copies that differ from their source")
    args = ap.parse_args()
    if args.check:
        problems = stale()
        print("\n".join(problems) if problems else "all copies match their sources")
        return 1 if problems else 0
    want = expected()
    for folder, _ in FOLDERS:
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.py"):
            if old not in want:
                old.unlink()
    for path, text in want.items():
        path.write_text(text, encoding="utf-8")
    print(f"wrote {len(want)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
