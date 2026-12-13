import re
from functools import lru_cache

import numpy as np
import pandas as pd


CATEGORIES = ["category", "location_id"]
BASE = [
    "day", *CATEGORIES, "pctr", "price", "item_age_days", "user_known",
    "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
EXTRA = ["pctr_percentile", "relative_price", "query_coverage"]
IDENTIFIER_FEATURES = ["number_coverage", "model_coverage", "number_disjoint", "model_disjoint"]
BGE_GROUP_FEATURES = ["bge_percentile", "bge_gap_to_best"]
WORDS = re.compile(r"[^\W_]+")


@lru_cache(maxsize=32000)
def tokens(value):
    return frozenset(WORDS.findall(value.lower()))


def coverage(query, title):
    q, t = tokens(query), tokens(title)
    return len(q & t) / len(q) if q and t else np.nan


@lru_cache(maxsize=32000)
def identifier_tokens(value):
    numbers, models = set(), set()
    for token in tokens(value):
        if token.isdecimal():
            numbers.add(token)
        elif any(char.isdecimal() for char in token) and any(char.isalpha() for char in token):
            models.add(token)
    return numbers, models


def identifier_features(query, title):
    query_numbers, query_models = identifier_tokens(query)
    title_numbers, title_models = identifier_tokens(title)
    if not title.strip():
        return (np.nan,) * 4
    number_matches = len(query_numbers & title_numbers)
    model_matches = len(query_models & title_models)
    return (
        number_matches / len(query_numbers) if query_numbers else np.nan,
        model_matches / len(query_models) if query_models else np.nan,
        float(number_matches == 0) if query_numbers and title_numbers else np.nan,
        float(model_matches == 0) if query_models and title_models else np.nan,
    )


def add_identifier_features(frame):
    pairs = zip(frame["query"].fillna(""), frame["title"].fillna(""))
    values = np.fromiter((identifier_features(q, t) for q, t in pairs),
                         dtype=np.dtype((np.float32, 4)), count=len(frame))
    frame[IDENTIFIER_FEATURES] = values
    identifier_tokens.cache_clear()
    tokens.cache_clear()


def add_bge_group_features(frame):
    groups = frame.groupby("search_id", sort=False).bge_cosine
    frame["bge_percentile"] = groups.rank(pct=True)
    frame["bge_gap_to_best"] = groups.transform("max") - frame.bge_cosine


def load_data(path, keep_text=False, labeled=True, keep_item=False):
    keys = ["search_id", "item_id"]
    cols = keys + BASE + ["query", "title"] + (["target"] if labeled else [])
    df = pd.read_csv(path, usecols=cols, dtype={key: str for key in keys})
    # Порядок item_id определяет разрешение ничьих при стабильной сортировке.
    df.sort_values(keys, inplace=True, ignore_index=True)
    groups = df.groupby("search_id", sort=False)
    df["pctr_percentile"] = groups.pctr.rank(pct=True)
    median = groups.price.transform("median")
    df["relative_price"] = df.price / median.where(median.gt(0))
    pairs = zip(df["query"].fillna(""), df["title"].fillna(""))
    df["query_coverage"] = np.fromiter((coverage(q, t) for q, t in pairs),
                                       dtype=np.float32, count=len(df))
    tokens.cache_clear()
    drops = ([] if keep_item else ["item_id"]) + ([] if keep_text else ["query", "title"])
    return df.drop(columns=drops)


def dcg(frame, score):
    ordered = frame[["search_id", "target"]].assign(score=score).sort_values("score", ascending=False, kind="stable")
    rank = ordered.groupby("search_id", sort=False).cumcount() + 1
    top = rank <= 10
    gain = ordered.target[top] / np.log2(rank[top] + 1)
    return gain.groupby(ordered.search_id[top]).sum()


def add_tfidf(history, *frames, character=False):
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Один документ на уникальную текстовую строку, независимо от числа показов.
    documents = pd.Index(history["title"].dropna().unique()).union(
        pd.Index(history["query"].dropna().unique()), sort=False)
    if character:
        # Та же спецификация и выборка словаря, что в гибридном пилоте.
        documents = documents.to_series().sample(min(50000, len(documents)), random_state=42)
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=2, dtype=np.float32)
        column = "char_tfidf_cosine"
    else:
        vectorizer = TfidfVectorizer(token_pattern=WORDS.pattern, dtype=np.float32,
                                     min_df=2, sublinear_tf=True)
        column = "tfidf_cosine"
    vectorizer.fit(documents)
    for frame in frames:
        values = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), 30000):
            batch = frame.iloc[start:start + 30000]
            queries, index = np.unique(batch["query"].fillna(""), return_inverse=True)
            q = vectorizer.transform(queries)[index]
            t = vectorizer.transform(batch["title"].fillna(""))
            similarity = np.asarray(q.multiply(t).sum(axis=1)).ravel()
            missing = batch["query"].isna() | batch["title"].isna()
            similarity[missing] = np.nan
            values[start:start + len(batch)] = similarity
        frame[column] = values
