from sklearn.model_selection import GroupShuffleSplit, PredefinedSplit


def grouped_split(df, holdout_day=4, validation_size=0.25, random_state=42):
    """Доля validation задаётся по числу выдач до holdout_day."""
    if df[["day", "search_id"]].isna().any().any():
        raise ValueError("Пропуск в day или search_id")
    if df.groupby("search_id", sort=False)["day"].nunique().gt(1).any():
        raise ValueError("Одна выдача встречается в нескольких днях")
    if df.empty or df["day"].max() != holdout_day:
        raise ValueError("Holdout должен совпадать с последним днём данных")

    folds = df["day"].eq(holdout_day).astype(int) - 1
    pool_idx, holdout_idx = next(PredefinedSplit(folds).split())
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=validation_size, random_state=random_state
    )
    groups = df["search_id"].iloc[pool_idx]
    train_idx, val_idx = next(splitter.split(groups, groups=groups))
    return {
        "train": df.iloc[pool_idx[train_idx]],
        "validation": df.iloc[pool_idx[val_idx]],
        "holdout": df.iloc[holdout_idx],
    }


def filter_training_groups(train, strategy="all"):
    """Сохраняет всех кандидатов подходящих выдач. Применяется после разбиения."""
    if strategy == "all":
        return train
    groups = train.groupby("search_id", sort=False)["target"]
    if strategy == "positive":
        keep = groups.transform("max").gt(0)
    elif strategy == "informative":
        keep = groups.transform("nunique").gt(1)
    else:
        raise ValueError("Стратегии отбора: all, positive, informative")
    return train.loc[keep]
