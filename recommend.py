import argparse
import csv
import hashlib
import math
import time
from tempfile import NamedTemporaryFile
from collections import defaultdict
from itertools import islice
from pathlib import Path

import duckdb

DAY = 86_400_000_000
MODELS = ("pop", "i2i", "mixed", "directed", "equal", "recent", "favorite")


def connect(folder):
    db = duckdb.connect(config={"threads": 4, "memory_limit": "3GB"})
    for name in ("catalog", "history", "requests", "requests_extra"):
        path = folder / f"{name}.parquet"
        if path.exists():
            db.read_parquet(str(path)).create_view(name)
    return db


def prepare(db, args):
    sql = db.execute
    cutoff = args.cutoff
    if args.validate:
        cutoff -= DAY
    sql(
        f"create temp view past as select * from history where event_time_offset_us <= {cutoff}"
    )
    prepare_catalog(db, args)
    prepare_queries(db, args, cutoff)
    prepare_candidates(db, cutoff)
    if args.validate:
        prepare_labels(db, cutoff)


def prepare_catalog(db, args):
    sql = db.execute
    # Исторического снимка нет. Восстанавливаем атрибуты только по прошлым событиям.
    if args.validate or args.activity == "observed":
        # Разбиваем объявления на части, чтобы агрегация помещалась в память.
        sql(
            "create temp table active (item_id integer,microcat_id integer,region_id integer,location_id integer)"
        )
        for bucket in range(16):
            sql(f"""insert into active select item_id,
                first(microcat_id order by event_time_offset_us desc,microcat_id,region_id,location_id),
                first(region_id order by event_time_offset_us desc,microcat_id,region_id,location_id),
                first(location_id order by event_time_offset_us desc,microcat_id,region_id,location_id)
                from past where abs(item_id::bigint % 16)={bucket} group by item_id""")
    else:
        sql("create temp view active as select * from catalog")


def prepare_queries(db, args, cutoff):
    sql = db.execute
    if args.validate:
        sql(
            f"""create temp table queries as select concat(user_id,'_',item_id) request_id,
            user_id,item_id anchor_item_id from past where event_type='view'
            and event_time_offset_us > {cutoff - DAY // 4}
            group by user_id,item_id order by md5(concat(user_id,'_',item_id)) limit 40000"""
        )
    else:
        source = "requests_extra" if args.extra else "requests"
        if sql(
            f"from {source} where anchor_view_offset_us > {cutoff} limit 1"
        ).fetchall():
            raise ValueError("Request contains an anchor view after the cutoff")
        sql(f"create temp view queries as select * from {source}")
    sql(
        """create temp table q as select request_id,user_id,anchor_item_id,microcat_id,region_id
           from queries left join active on anchor_item_id=item_id"""
    )
    sql("""create temp table contacts as select distinct user_id,item_id from past
           semi join q using(user_id) where event_type='first_text_message'""")


def prepare_candidates(db, cutoff):
    sql = db.execute
    # Запас покрывает якорь и все прошлые контакты даже у самого активного пользователя.
    cap = (
        101
        + sql(
            "select coalesce(max(n),0) from (select count(*) n from contacts group by user_id)"
        ).fetchone()[0]
    )
    sql(f"""create temp table popular as with counts as (
            select item_id,count(*) n from past where event_time_offset_us > {cutoff-3*DAY}
            group by item_id)
            select microcat_id,region_id,item_id,coalesce(n,0) n from active
            semi join q using(microcat_id,region_id) left join counts using(item_id)
            qualify row_number() over(partition by microcat_id,region_id
            order by coalesce(n,0) desc,item_id) <= {cap}""")
    # У событий с одинаковым временем неизвестен порядок. Такую пару пропускаем.
    sql(f"""create temp table neighbors as with seq as (
        select *,lag(item_id) over w anchor,lag(event_type) over w prev_type,
        lag(event_time_offset_us) over w prev_time from past
        where event_time_offset_us > {cutoff-3*DAY} and event_type in ('view','first_text_message')
        window w as (partition by user_id,microcat_id,region_id order by event_time_offset_us,item_id,event_type))
        select anchor,s.item_id,count(*) filter(where event_type='view') views,
        count(*) filter(where event_type='first_text_message') msgs,
        count(distinct s.user_id) filter(where event_type='view') transition_users
        from seq s join active a using(item_id,microcat_id,region_id)
        semi join q on q.anchor_item_id=s.anchor and q.region_id=s.region_id and q.microcat_id=s.microcat_id
        where prev_type='view' and anchor<>s.item_id and event_time_offset_us-prev_time between 1 and 1800000000
        group by anchor,s.item_id""")


def prepare_labels(db, cutoff):
    db.execute(
        f"""create temp table labels as select distinct q.request_id,h.item_id
        from history h join q using(user_id) join active a on a.item_id=h.item_id
        and a.microcat_id=q.microcat_id and a.region_id=q.region_id
        anti join contacts c on c.user_id=h.user_id and c.item_id=h.item_id
        where h.event_type='first_text_message' and h.item_id<>q.anchor_item_id
        and h.event_time_offset_us > {cutoff} and h.event_time_offset_us <= {cutoff+DAY}"""
    )


def grouped(db, query):
    result = defaultdict(list)
    cursor = db.execute(query)
    while rows := cursor.fetchmany(65536):
        for *keys, value in rows:
            result[tuple(keys)].append(value)
    return result


def personal_history(db, cutoff, include_favorite_time=False):
    favorite_time = ", favorite_time" if include_favorite_time else ""
    # Берём рынок из доступного снимка: атрибуты объявления могли измениться.
    return grouped(
        db,
        f"""with seen as (
        select h.user_id,a.microcat_id,a.region_id,h.item_id,
               max(event_time_offset_us) last_time,
               max(event_time_offset_us + case when event_type='favorite' then {DAY} else 0 end) boosted,
               max(event_time_offset_us) filter(where event_type='favorite') favorite_time
        from past h join active a using(item_id)
        semi join q on h.user_id=q.user_id and a.microcat_id=q.microcat_id and a.region_id=q.region_id
        where h.event_time_offset_us > {cutoff-3*DAY} and event_type in ('view','favorite')
        group by all)
        select user_id,microcat_id,region_id,(item_id,last_time,boosted{favorite_time}) from seen""",
    )


def metrics(ids, relevant):
    """Recall@100 и NDCG@10 для одного запроса с бинарными метками."""
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated recommendation")
    if not relevant:
        return 0.0, 0.0
    recall = len(relevant.intersection(ids[:100])) / len(relevant)
    dcg = sum(
        1 / math.log2(pos + 1)
        for pos, item in enumerate(ids[:10], 1)
        if item in relevant
    )
    idcg = sum(1 / math.log2(pos + 1) for pos in range(1, min(10, len(relevant)) + 1))
    return recall, dcg / idcg


def source_lists(popular, neighbors, excluded, model, limit, history):
    pop = list(islice((i for i in popular if i not in excluded), limit))
    if model == "pop":
        return pop, [], []
    edges = [
        (i, v + (4 * m if model == "directed" else 0))
        for i, v, m in neighbors
        if i not in excluded
    ]
    edges = sorted(((i, s) for i, s in edges if s), key=lambda x: (-x[1], x[0]))
    recent = []
    if model in ("recent", "favorite"):
        index = 2 if model == "favorite" else 1
        recent = sorted(
            (row for row in history if row[0] not in excluded),
            key=lambda row: (-row[index], row[0]),
        )[:limit]
    return pop, edges[:limit], recent


def rank(popular, neighbors, excluded, model, limit, history=()):
    pop, edges, recent = source_lists(
        popular, neighbors, excluded, model, limit, history
    )
    if model == "pop":
        return pop
    if model == "i2i":
        return [item for item, _ in edges]
    scores = favorite_scores(
        pop, edges, recent, i2i_weight=1 if model == "equal" else 2
    )
    return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def favorite_scores(pop, edges, recent, i2i_weight=2):
    scores = {item: 1 / (20 + rank) for rank, item in enumerate(pop)}
    for rank, (item, _) in enumerate(edges):
        scores[item] = scores.get(item, 0) + i2i_weight / (20 + rank)
    for rank, row in enumerate(recent):
        item = row[0]
        scores[item] = scores.get(item, 0) + 4 / (20 + rank)
    return scores


def evaluate(db, queries, pop, edges, contacts, personal):
    labels = grouped(db, "select request_id,item_id from labels")
    for model in MODELS:
        start = time.perf_counter()
        recall = ndcg = 0.0
        for rid, user, anchor, cat, region in queries:
            relevant = set(labels.get((rid,), ()))
            if not relevant:
                continue
            ids = rank(
                pop[cat, region],
                edges[anchor,],
                {anchor, *contacts[user,]},
                model,
                100,
                personal.get((user, cat, region), ()),
            )
            query_recall, query_ndcg = metrics(ids, relevant)
            recall += query_recall
            ndcg += query_ndcg
        print(
            model,
            "queries,positive,recall,ndcg,all_recall,all_ndcg,seconds:",
            len(queries),
            len(labels),
            recall / max(1, len(labels)),
            ndcg / max(1, len(labels)),
            recall / len(queries),
            ndcg / len(queries),
            round(time.perf_counter() - start, 3),
        )


def run(args):
    start = time.perf_counter()
    db = connect(args.data)
    prepare(db, args)
    pop = grouped(
        db, "select microcat_id,region_id,item_id from popular order by n desc,item_id"
    )
    edges = grouped(db, "select anchor,(item_id,views,msgs) from neighbors")
    contacts = grouped(db, "select user_id,item_id from contacts")
    queries = db.execute("select * from q order by request_id").fetchall()
    personal = {}
    if args.validate or args.model in ("recent", "favorite"):
        personal = personal_history(
            db, args.cutoff - DAY if args.validate else args.cutoff
        )
    ready = time.perf_counter()
    print("preparation seconds:", round(ready - start, 2), flush=True)
    if len({q[0] for q in queries}) != len(queries) or any(
        q[3] is None for q in queries
    ):
        raise ValueError("Duplicate request ID or missing anchor metadata")
    if args.validate:
        evaluate(db, queries, pop, edges, contacts, personal)
    else:
        short = empty = 0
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
                writer.writerow(["request_id", "item_ids"])
                for rid, user, anchor, cat, region in queries:
                    ids = rank(
                        pop[cat, region],
                        edges[anchor,],
                        {anchor, *contacts[user,]},
                        args.model,
                        100,
                        personal.get((user, cat, region), ()),
                    )[:10]
                    writer.writerow([rid, " ".join(map(str, ids))])
                    short += len(ids) < 10
                    empty += not ids
            elapsed = time.perf_counter() - ready
            verify(db, staged, args.extra)
            staged.replace(args.output)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        print(
            "rows,short,empty,bytes,sha256:",
            len(queries),
            short,
            empty,
            args.output.stat().st_size,
            hashlib.file_digest(args.output.open("rb"), "sha256").hexdigest(),
        )
        print("generation seconds:", round(elapsed, 2))
    print("total seconds:", round(time.perf_counter() - start, 2))


def verify(db, path, extra):
    with path.open(encoding="utf-8") as file:
        if next(csv.reader(file), []) != ["request_id", "item_ids"]:
            raise ValueError("Invalid CSV header")
    db.read_csv(str(path), header=True, all_varchar=True).create_view("answer")
    if not db.execute(
        """select count(*)=count(distinct request_id) and count(*)=(select count(*) from q)
        from answer"""
    ).fetchone()[0]:
        raise ValueError("Incorrect or repeated request IDs")
    if db.execute("from answer anti join q using(request_id) limit 1").fetchall():
        raise ValueError("Unknown request ID")
    if db.execute(
        """with ids as (select request_id,
        unnest(string_split(item_ids,' '))::integer item_id from answer)
        select request_id from ids group by request_id having count(*)>10 or count(*)<>count(distinct item_id)
        union all select q.request_id from ids join q using(request_id) left join active a using(item_id)
        left join contacts c using(user_id,item_id) where a.item_id is null or q.anchor_item_id=ids.item_id
        or q.region_id is null or a.region_id is null or q.microcat_id<>a.microcat_id or q.region_id<>a.region_id or c.item_id is not null limit 1"""
    ).fetchall():
        raise ValueError("Invalid recommendation list")
    if not extra and path.stat().st_size > 5_000_000:
        raise ValueError("Answer exceeds 5 MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="favorite")
    parser.add_argument(
        "--activity", choices=("catalog", "observed"), default="catalog"
    )
    parser.add_argument("--cutoff", type=int, default=0)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("answer_extra.csv" if args.extra else "answer.csv")
    run(args)
