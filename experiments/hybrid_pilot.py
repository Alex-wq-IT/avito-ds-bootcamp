"""Проверка текстовых сигналов на полных выдачах из дней 3 и 4."""
import argparse
from pathlib import Path

import pandas as pd

from features.semantic_features import semantic_score
from alternatives.lambdamart.model import make_ranker
from features.tabular import BASE, CATEGORIES, EXTRA, add_tfidf, dcg, load_data


def evaluate(data, valid, day, threads):
    history = data.loc[data.day < day]
    add_tfidf(history, valid, character=True)
    valid.rename(columns={"char_tfidf_cosine": "char"}, inplace=True)

    labels = history.groupby("search_id").target
    train = history.loc[labels.transform("max") != labels.transform("min")]
    features = BASE + EXTRA
    model = make_ranker(120, threads)
    model.fit(train[features], train.target, group=train.groupby("search_id", sort=False).size(),
              categorical_feature=CATEGORIES)
    valid["extended"] = model.predict(valid[features])
    ranks = valid.groupby("search_id")[["extended", "char", "dense"]].rank(
        ascending=False, method="average", na_option="bottom")
    reciprocal = 1 / (60 + ranks)
    scores = {"extended": valid.extended, "char": -ranks.char, "dense": -ranks.dense,
              "char+dense": reciprocal.char + reciprocal.dense,
              "extended+char": 4 * reciprocal.extended + reciprocal.char,
              "extended+dense": 4 * reciprocal.extended + reciprocal.dense,
              "extended+hybrid": 4 * reciprocal.extended + (reciprocal.char + reciprocal.dense) / 2}
    ideal = dcg(valid, valid.target)
    metrics = pd.DataFrame({key: dcg(valid, score) / ideal for key, score in scores.items()})
    delta = metrics.sub(metrics.extended, axis=0)
    result = pd.DataFrame({"NDCG": metrics.mean(), "delta": delta.mean(),
                           "lower95": delta.mean()-1.96*delta.sem(), "upper95": delta.mean()+1.96*delta.sem()})
    print(f"День {day}, {len(metrics)} выдач\n{result.round(5)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data/train.csv")
    parser.add_argument("--model", default="BAAI/bge-m3", help="BAAI/bge-m3 или путь к его локальной копии")
    parser.add_argument("--groups", type=int, default=128, help="Число случайных оцениваемых выдач на день")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.groups, args.threads) < 1:
        parser.error("Параметры groups и threads должны быть положительными")
    df = load_data(args.data, keep_text=True)
    folds = []
    for day in (3, 4):
        part = df.loc[df.day == day]
        maximum = part.groupby("search_id").target.max()
        eligible = maximum[maximum.gt(0)]
        ids = eligible.sample(min(args.groups, len(eligible)), random_state=42+day).index
        folds.append(part.loc[part.search_id.isin(ids)])
    pilot = pd.concat(folds).copy()
    pilot["dense"] = semantic_score(pilot, args.model, args.threads)
    for day in (3, 4):
        evaluate(df, pilot.loc[pilot.day == day].copy(), day, args.threads)


if __name__ == "__main__":
    main()
