"""Обучить ранкер на train и сохранить скоры для всех кандидатов test."""
import argparse
from pathlib import Path

from features.cache_embeddings import DEFAULT_CACHE, score_from_cache
from pack_submission import CANDIDATE_KEY, align_predictions
from alternatives.lambdamart.model import make_ranker
from features.tabular import (
    BASE, BGE_GROUP_FEATURES, CATEGORIES, EXTRA, IDENTIFIER_FEATURES,
    add_bge_group_features, add_identifier_features, load_data,
)

ROOT = Path(__file__).resolve().parents[2]
FEATURE_BLOCKS = {
    "bge": [],
    "identifiers": IDENTIFIER_FEATURES,
    "group": BGE_GROUP_FEATURES,
    "both": IDENTIFIER_FEATURES + BGE_GROUP_FEATURES,
}


def prepare(frame, cache, extra_features):
    frame["bge_cosine"] = score_from_cache(frame, cache)
    if "model_coverage" in extra_features:
        add_identifier_features(frame)
    if "bge_percentile" in extra_features:
        add_bge_group_features(frame)
    return frame.drop(columns=["query", "title"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("submission.csv"))
    parser.add_argument("--features", choices=FEATURE_BLOCKS, default="bge")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error("Укажите новый файл --output и положительное число потоков.")

    model = make_ranker(120, args.threads)
    extra = FEATURE_BLOCKS[args.features]
    features = BASE + EXTRA + ["bge_cosine"] + extra
    print("Подготовка train ...", flush=True)
    train = load_data(args.train, keep_text=True)
    labels = train.groupby("search_id", sort=False).target
    # Во всех обучающих выдачах с предпочтениями сохраняем полный набор кандидатов.
    train = train.loc[labels.transform("min").ne(labels.transform("max"))].copy()
    train = prepare(train, args.cache, extra)
    sizes = train.groupby("search_id", sort=False).size().to_numpy()
    print(f"Обучение на {len(sizes):,} выдачах ...", flush=True)
    model.fit(train[features], train.target, group=sizes, categorical_feature=CATEGORIES)
    del train, labels

    print("Подготовка test и прогноз ...", flush=True)
    test = load_data(args.test, keep_text=True, labeled=False, keep_item=True)
    test = prepare(test, args.cache, extra)
    predictions = test[CANDIDATE_KEY].assign(score=model.predict(test[features]))
    predictions = align_predictions(test[CANDIDATE_KEY], predictions)
    predictions.to_csv(args.output, index=False, mode="x")
    print(f"{args.output} — {len(predictions):,} прогнозов", flush=True)


if __name__ == "__main__":
    main()
