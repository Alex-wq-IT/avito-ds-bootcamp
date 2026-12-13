"""Сравнить LambdaMART и трёхклассовый LightGBM на днях 3 и 4."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features.cache_embeddings import DEFAULT_CACHE, score_from_cache
from alternatives.lambdamart.model import make_ranker
from features.tabular import (
    CATEGORIES,
    add_bge_group_features, dcg, load_data,
)

from best_model.model import FEATURES, fit_classifier, expected_gain


def compare_day(frame, day, threads):
    history = frame.loc[frame.day < day]
    valid = frame.loc[frame.day == day]
    labels = history.groupby("search_id", sort=False).target
    ranked_train = history.loc[labels.transform("min").ne(labels.transform("max"))]
    sizes = ranked_train.groupby("search_id", sort=False).size().to_numpy()
    print(f"День {day}: LambdaMART, {len(ranked_train):,} показов", flush=True)
    ranker = make_ranker(120, threads)
    ranker.fit(ranked_train[FEATURES], ranked_train.target, group=sizes,
               categorical_feature=CATEGORIES)
    valid_features = valid[FEATURES]
    scores = {"LambdaMART": ranker.predict(valid_features)}
    for name, train in [("multiclass_same", ranked_train), ("multiclass_all", history)]:
        print(f"День {day}: {name}, {len(train):,} показов", flush=True)
        classifier = fit_classifier(train, threads)
        scores[name] = expected_gain(classifier, valid_features)

    ideal = dcg(valid, valid.target)
    metrics = pd.DataFrame({name: dcg(valid, score) / ideal for name, score in scores.items()})
    contacts = valid.groupby("search_id").target.max().reindex(metrics.index).eq(3)
    return metrics, contacts


def summarize(metrics, contacts, name):
    paired = metrics.sub(metrics["LambdaMART"], axis=0)
    margin = 1.96 * paired.sem()
    table = pd.DataFrame({
        "NDCG@10": metrics.mean(),
        "Контакты NDCG@10": metrics.loc[contacts].mean(),
        "Δ к LambdaMART": paired.mean(),
        "95% нижняя": paired.mean() - margin,
        "95% верхняя": paired.mean() + margin,
    })
    print(f"\n{name} — {len(metrics):,} выдач ({contacts.sum():,} с контактом)")
    print(table.to_string(float_format=lambda value: f"{value:.6f}"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/train.csv")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")

    print("Чтение данных и кэша BGE-M3 ...", flush=True)
    frame = load_data(args.data, keep_text=True)
    has_action = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
    # День 4 нужен только для оценки на выдачах с действием.
    frame = frame.loc[frame.day.lt(4) | (frame.day.eq(4) & has_action)].copy()
    frame["bge_cosine"] = score_from_cache(frame, args.cache)
    frame.drop(columns=["query", "title"], inplace=True)
    add_bge_group_features(frame)

    results, contact_results = [], []
    for day in (3, 4):
        # В истории сохраняем все показы для multiclass_all.
        metrics, contacts = compare_day(frame, day, args.threads)
        evaluated = metrics["LambdaMART"].notna()
        metrics, contacts = metrics.loc[evaluated], contacts.loc[evaluated]
        summarize(metrics, contacts, f"День {day}")
        results.append(metrics)
        contact_results.append(contacts)
    summarize(pd.concat(results), pd.concat(contact_results), "Оба дня")


if __name__ == "__main__":
    main()
