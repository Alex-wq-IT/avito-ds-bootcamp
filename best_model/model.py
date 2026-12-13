from features.tabular import BASE, EXTRA, BGE_GROUP_FEATURES, CATEGORIES

FEATURES = BASE + EXTRA + ["bge_cosine"] + BGE_GROUP_FEATURES


def fit_classifier(train, threads):
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(objective="multiclass", n_estimators=120, learning_rate=0.05,
                           num_leaves=31, min_child_samples=100, n_jobs=threads,
                           random_state=42, verbosity=-1)
    model.fit(train[FEATURES], train.target, categorical_feature=CATEGORIES)
    return model


def expected_gain(model, features):
    return model.predict_proba(features) @ model.classes_.astype(float)
