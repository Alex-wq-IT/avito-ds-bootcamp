"""Временная валидация LambdaMART по конкурсному NDCG@10."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features.tabular import (BASE, EXTRA, BGE_GROUP_FEATURES, IDENTIFIER_FEATURES, CATEGORIES,
                             load_data, dcg, add_tfidf, add_bge_group_features, add_identifier_features)
from alternatives.lambdamart.model import make_ranker


def run_day(df, day, trees, threads, ablation=False, char_tfidf=False, feature_blocks=False):
    history = df.loc[df.day < day]
    train = history
    valid = df.loc[df.day == day].copy()
    if valid.empty or train.empty:
        raise ValueError(f"Недостаточно данных для дня {day}")
    # Для группы с одинаковыми метками LambdaRank не может составить пары.
    labels = train.groupby("search_id", sort=False).target
    train = train.loc[labels.transform("max").ne(labels.transform("min"))].copy()
    sizes = train.groupby("search_id", sort=False).size().to_numpy()
    ideal = dcg(valid, valid.target)
    ideal = ideal[ideal > 0]
    contact = valid.groupby("search_id").target.max().eq(3).reindex(ideal.index)
    print(f"\nДень {day}: обучение на {len(sizes):,} выдачах с разными метками, "
          f"оценка на {len(ideal):,} выдачах с действием ({contact.sum():,} с контактом).", flush=True)
    # Вторая компонента меньше единицы и монотонна по pctr.
    pctr_rank = valid.groupby("search_id", sort=False).pctr.rank(pct=True)
    scores = {"pctr": valid.pctr,
              "seen+pctr": 2 * valid.user_item_views_7d.gt(0).astype(int) + pctr_rank}
    variants = [("base", BASE), ("extended", BASE + EXTRA)]
    if ablation:
        add_tfidf(history, train, valid)
        for feature in EXTRA:
            variants.append(("without_" + feature, BASE + [f for f in EXTRA if f != feature]))
        variants.append(("extended+tfidf", BASE + EXTRA + ["tfidf_cosine"]))
    if char_tfidf:
        print("Расчёт символьного TF-IDF ...", flush=True)
        add_tfidf(history, train, valid, character=True)
        variants.append(("extended+char", BASE + EXTRA + ["char_tfidf_cosine"]))
    if "bge_cosine" in df:
        bge = BASE + EXTRA + ["bge_cosine"]
        variants.append(("extended+bge", bge))
        if feature_blocks:
            variants.extend([
                ("bge+identifiers", bge + IDENTIFIER_FEATURES),
                ("bge+group", bge + BGE_GROUP_FEATURES),
                ("bge+both", bge + IDENTIFIER_FEATURES + BGE_GROUP_FEATURES),
            ])
    for name, features in variants:
        print(f"Обучение {name} ...", flush=True)
        model = make_ranker(trees, threads)
        model.fit(train[features], train.target, group=sizes, categorical_feature=CATEGORIES)
        scores[name] = model.predict(valid[features])
    metrics = pd.DataFrame({name: dcg(valid, score).reindex(ideal.index) / ideal
                            for name, score in scores.items()})
    result = pd.DataFrame({"NDCG@10": metrics.mean(),
                           "дельта к seen+pctr": metrics.sub(metrics["seen+pctr"], axis=0).mean(),
                           "NDCG@10 выдач с контактом": metrics.loc[contact].mean()})
    if ablation or char_tfidf or "bge_cosine" in df:
        differences = metrics.sub(metrics["extended"], axis=0)
        margin = 1.96 * differences.sem()
        result["дельта к extended"] = differences.mean()
        result["95% нижняя"] = differences.mean() - margin
        result["95% верхняя"] = differences.mean() + margin
    if feature_blocks:
        reference = "extended+bge"
        delta_bge = metrics.sub(metrics[reference], axis=0)
        result["дельта к extended+bge"] = delta_bge.mean()
        result["95% нижняя к BGE"] = delta_bge.mean() - 1.96 * delta_bge.sem()
        result["95% верхняя к BGE"] = delta_bge.mean() + 1.96 * delta_bge.sem()
        has_identifier = valid.groupby("search_id")[IDENTIFIER_FEATURES[:2]].count().gt(0).any(axis=1)
        result["NDCG@10 запросов с обозначением"] = metrics.loc[has_identifier.reindex(ideal.index)].mean()
    print(result.to_string(float_format=lambda value: f"{value:.6f}"))
    delta = metrics.extended - metrics.base
    print(f"extended − base: {delta.mean():+.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/train.csv")
    parser.add_argument("--days", nargs="+", type=int, choices=[3, 4], default=[3, 4])
    parser.add_argument("--trees", type=int, default=120)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ablation", action="store_true", help="Исключить по одному признаку и проверить словарный TF-IDF")
    parser.add_argument("--char-tfidf", action="store_true", help="Добавить символьный TF-IDF как признак LambdaMART")
    semantic = parser.add_mutually_exclusive_group()
    semantic.add_argument("--bge-local", type=Path, help="Каталог весов BGE-M3 для офлайн-расчёта")
    semantic.add_argument("--bge-cache", type=Path, help="Готовый кэш векторов BGE-M3")
    parser.add_argument("--feature-blocks", action="store_true",
                        help="Сравнить признаки обозначений и относительные скоры BGE")
    args = parser.parse_args()
    if args.feature_blocks and not (args.bge_cache or args.bge_local):
        parser.error("--feature-blocks требует --bge-cache или --bge-local")
    if min(args.trees, args.threads) < 1:
        parser.error("--trees и --threads должны быть положительными")
    import lightgbm  # Проверяем установку до чтения большого CSV.

    print(f"LightGBM {lightgbm.__version__}, деревьев: {args.trees}. Подготовка данных ...", flush=True)
    use_bge = bool(args.bge_local or args.bge_cache)
    df = load_data(args.data, keep_text=args.ablation or args.char_tfidf or use_bge)
    if use_bge:
        # Нулевые выдачи не входят в оценку, группы с одинаковыми метками не дают обучающих пар.
        labels = df.groupby("search_id", sort=False).target
        maximum = labels.transform("max")
        needed = ((df.day < max(args.days)) & maximum.ne(labels.transform("min"))) | (
            df.day.isin(args.days) & maximum.gt(0))
        df["bge_cosine"] = np.nan
        pairs = df.loc[needed, ["query", "title"]]
        if args.bge_cache:
            from features.cache_embeddings import score_from_cache

            scores = score_from_cache(pairs, args.bge_cache)
        else:
            from features.semantic_features import semantic_score

            scores = semantic_score(pairs, args.bge_local, args.threads, offline=True)
        df.loc[needed, "bge_cosine"] = scores
    if args.feature_blocks:
        print("Расчёт обозначений и относительных скоров BGE ...", flush=True)
        add_identifier_features(df)
        add_bge_group_features(df)
    for day in args.days:
        run_day(df, day, args.trees, args.threads, args.ablation, args.char_tfidf, args.feature_blocks)


if __name__ == "__main__":
    main()
