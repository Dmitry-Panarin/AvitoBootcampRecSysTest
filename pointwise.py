"""Pointwise CatBoost и временная оценка одного пула кандидатов."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

import recommend as base
from rank_features import prepare_slice

TRAIN_DAYS = (10, 7, 4)
VALID_DAY = 2
TEST_DAY = 1
METADATA = {"request_id", "item_id", "target"}
PARAMS = dict(
    iterations=300,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    random_seed=42,
    task_type="CPU",
    thread_count=4,
    allow_writing_files=False,
)


def load_slice(paths, train=False):
    with duckdb.connect(config={"threads": 4, "memory_limit": "2GB"}) as db:
        columns = db.execute(
            "describe select * from read_parquet(?)", [str(paths[0])]
        ).fetchall()
        features = [name for name, *_ in columns if name not in METADATA]
        numeric = ", ".join(
            name if name == "favorite_score" else f"{name}::float as {name}"
            for name in features
        )
        # У запроса без целей все пары отрицательные. Используем тот же отбор, что и для остальных.
        sample = (
            """where target=1 or personal_rank is not null or pop_rank<=10
                    or md5_number_lower(concat(request_id,'/',item_id))%10=0"""
            if train
            else ""
        )
        frame = db.execute(
            f"""select request_id,item_id,target,{numeric}
            from read_parquet(?,filename=true) {sample}
            order by filename,request_id,favorite_score desc,item_id""",
            [[str(p) for p in paths]],
        ).df()
    return frame, features


def score_candidates(frame, model, features):
    start = time.perf_counter()
    frame["catboost"] = model.predict_proba(frame[features], thread_count=4)[:, 1]
    # Процентили в рамках запроса не зависят от абсолютной шкалы вероятностей.
    ranks = frame.groupby("request_id", sort=False)[
        ["favorite_score", "catboost"]
    ].rank(pct=True)
    frame["blend"] = 0.20 * ranks["favorite_score"] + 0.80 * ranks["catboost"]
    print(
        "prediction and blend seconds",
        round(time.perf_counter() - start, 2),
        flush=True,
    )


def evaluate(frame, labels_path):
    with duckdb.connect() as db:
        db.read_parquet(str(labels_path)).create_view("labels")
        labels = base.grouped(db, "select request_id,item_id from labels")
    result = {}
    for method in ("favorite_score", "catboost", "blend"):
        start = time.perf_counter()
        ranked = frame[frame["request_id"].isin(key[0] for key in labels)]
        ranked = ranked.sort_values(
            ["request_id", method, "item_id"], ascending=[True, False, True]
        )
        observed = (
            ranked.groupby("request_id", sort=False)["item_id"].agg(list).to_dict()
        )
        pairs = [
            base.metrics(observed.get(key[0], []), set(targets))
            for key, targets in labels.items()
        ]
        recall, ndcg = np.mean(pairs, axis=0)
        result[method] = float(ndcg)
        print(
            method,
            "positive queries",
            len(labels),
            "recall100",
            round(recall, 8),
            "ndcg10",
            round(ndcg, 8),
            "evaluation seconds",
            round(time.perf_counter() - start, 2),
        )
    return result


def train(args):
    start = time.perf_counter()
    args.work.mkdir(parents=True, exist_ok=True)
    days = (*TRAIN_DAYS, VALID_DAY, TEST_DAY)
    paths = {
        day: (
            args.work / f"day{day}.parquet"
            if args.prepared
            else prepare_slice(args.data, args.work, day)
        )
        for day in days
    }
    train_frame, features = load_slice([paths[day] for day in TRAIN_DAYS], train=True)
    valid, _ = load_slice([paths[VALID_DAY]])
    print(
        "train rows, positives",
        len(train_frame),
        int(train_frame.target.sum()),
        "validation rows, positives",
        len(valid),
        int(valid.target.sum()),
        flush=True,
    )
    model = CatBoostClassifier(**PARAMS)
    fit_start = time.perf_counter()
    model.fit(
        train_frame[features],
        train_frame.target,
        eval_set=(valid[features], valid.target),
        early_stopping_rounds=30,
        verbose=50,
    )
    print(
        "fit seconds",
        round(time.perf_counter() - fit_start, 2),
        "trees",
        model.tree_count_,
    )
    del train_frame
    score_candidates(valid, model, features)
    validation = evaluate(valid, args.work / f"labels{VALID_DAY}.parquet")
    selected = max(validation, key=validation.get)
    print("selected before final test", selected, flush=True)
    del valid
    test, _ = load_slice([paths[TEST_DAY]])
    print("final rows, positives", len(test), int(test.target.sum()))
    score_candidates(test, model, features)
    final = evaluate(test, args.work / f"labels{TEST_DAY}.parquet")
    approved = (
        selected != "favorite_score" and final[selected] > final["favorite_score"]
    )
    for importance, name in sorted(
        zip(model.feature_importances_, features), reverse=True
    )[:15]:
        print("importance", name, round(float(importance), 3))
    model.save_model(str(args.model))
    args.model.with_suffix(".json").write_text(
        json.dumps(
            {
                "selected": selected,
                "approved": approved,
                "validation": validation,
                "final": final,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "training pipeline seconds", round(time.perf_counter() - start, 2), flush=True
    )


def predict(args):
    start = time.perf_counter()
    config = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    if not config["approved"]:
        raise ValueError("The held-out slice did not confirm the selected model")
    args.work.mkdir(parents=True, exist_ok=True)
    path = prepare_slice(args.data, args.work, None, args.cutoff, args.activity)
    frame, features = load_slice([path])
    model = CatBoostClassifier().load_model(str(args.model))
    score_candidates(frame, model, features)
    frame = frame.sort_values(
        ["request_id", config["selected"], "item_id"],
        ascending=[True, False, True],
    )
    output = frame.groupby("request_id", sort=False).head(10)
    items = output.groupby("request_id", sort=False)["item_id"].agg(list).to_dict()
    with base.connect(args.data) as db:
        db.execute(
            f"create temp view past as select * from history where event_time_offset_us<={args.cutoff}"
        )
        base.prepare_catalog(
            db, SimpleNamespace(validate=False, activity=args.activity)
        )
        base.prepare_queries(
            db, SimpleNamespace(validate=False, extra=False), args.cutoff
        )
        requests = [
            row[0]
            for row in db.execute(
                "select request_id from q order by request_id"
            ).fetchall()
        ]
        staged = None
        try:
            with NamedTemporaryFile(
                "w",
                dir=args.output.parent,
                suffix=".csv",
                encoding="utf-8",
                newline="",
                delete=False,
            ) as file:
                staged = Path(file.name)
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("request_id", "item_ids"))
                for request in requests:
                    writer.writerow(
                        (request, " ".join(map(str, items.get(request, ()))))
                    )
            base.verify(db, staged, extra=False)
            staged.replace(args.output)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
    with args.output.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    print(
        "rows",
        len(requests),
        "short",
        sum(len(v) < 10 for v in items.values()) + len(requests) - len(items),
        "empty",
        len(requests) - len(items),
        "bytes",
        args.output.stat().st_size,
        "sha256",
        digest,
    )
    print("inference pipeline seconds", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "predict"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path(".tmp/rank_v2"))
    parser.add_argument("--model", type=Path, default=Path(".tmp/rank_v2/model.cbm"))
    parser.add_argument("--output", type=Path, default=Path("answer_v2.csv"))
    parser.add_argument(
        "--prepared", action="store_true", help="Use existing historical feature files"
    )
    parser.add_argument("--cutoff", type=int, default=0)
    parser.add_argument(
        "--activity", choices=("catalog", "observed"), default="catalog"
    )
    args = parser.parse_args()
    (train if args.mode == "train" else predict)(args)
