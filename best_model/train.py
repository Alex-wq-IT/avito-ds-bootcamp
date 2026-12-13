"""Обучение классификатора и построение прогноза на test."""
import argparse
from pathlib import Path

from best_model.model import FEATURES, expected_gain, fit_classifier
from features.cache_embeddings import DEFAULT_CACHE, ROOT, score_from_cache
from features.tabular import add_bge_group_features, load_data
from pack_submission import CANDIDATE_KEY, align_predictions, pack_submission


def prepare(frame, cache):
    frame["bge_cosine"] = score_from_cache(frame, cache)
    add_bge_group_features(frame)
    return frame.drop(columns=["query", "title"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    outputs = [output / name for name in ("model.txt", "submission.csv", "submission-top10.txt")]
    if any(path.exists() for path in outputs):
        parser.error("Укажите свободный каталог --output-dir для нового прогона.")
    print("Подготовка обучения", flush=True)
    train = load_data(ROOT / "data/train.csv", keep_text=True)
    groups = train.groupby("search_id").target
    train = train.loc[groups.transform("min").ne(groups.transform("max"))].copy()
    del groups
    model = fit_classifier(prepare(train, args.cache), args.threads)
    model.booster_.save_model(str(outputs[0]))
    del train
    print("Прогноз на test", flush=True)
    test = load_data(ROOT / "data/test.csv", labeled=False, keep_text=True, keep_item=True)
    test = prepare(test, args.cache)
    predictions = test[CANDIDATE_KEY].assign(score=expected_gain(model, test[FEATURES]))
    aligned = align_predictions(test[CANDIDATE_KEY], predictions)
    aligned.to_csv(outputs[1], index=False)
    outputs[2].write_text(pack_submission(aligned), encoding="ascii")
    print(f"Готово: {len(aligned):,} прогнозов в {output}", flush=True)


if __name__ == "__main__":
    main()
