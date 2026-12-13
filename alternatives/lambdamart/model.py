def make_ranker(trees, threads):
    from lightgbm import LGBMRanker

    return LGBMRanker(objective="lambdarank", label_gain=[0, 1, 2, 3],
                      lambdarank_truncation_level=13, n_estimators=trees,
                      learning_rate=0.05, num_leaves=31, min_child_samples=100,
                      n_jobs=threads, random_state=42, verbosity=-1)
