"""Кандидаты и признаки для повторного ранжирования."""

import csv
import time
from pathlib import Path
from types import SimpleNamespace

import recommend as base

DAY = base.DAY
POOL_SIZE = 100


def build_pool(db, cutoff, path):
    pop = base.grouped(
        db, "select microcat_id,region_id,item_id from popular order by n desc,item_id"
    )
    edges = base.grouped(db, "select anchor,(item_id,views,msgs) from neighbors")
    contacts = base.grouped(db, "select user_id,item_id from contacts")
    history = base.personal_history(db, cutoff, include_favorite_time=True)
    queries = db.execute("from q order by request_id").fetchall()
    if len({row[0] for row in queries}) != len(queries) or any(
        row[3] is None for row in queries
    ):
        raise ValueError("Duplicate request ID or missing anchor metadata")
    coverage = None
    if db.execute(
        "select count(*) from duckdb_tables() where table_name='labels'"
    ).fetchone()[0]:
        coverage = base.grouped(db, "select request_id,item_id from labels")
    recall = [0.0] * 6
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            (
                "request_id",
                "item_id",
                "favorite_score",
                "pop_rank",
                "i2i_rank",
                "personal_rank",
                "favorite_rank",
                "transition_count",
                "source_count",
            )
        )
        for request, user, anchor, category, region in queries:
            excluded = {anchor, *contacts.get((user,), ())}
            seen = history.get((user, category, region), ())
            popular, similar, personal = base.source_lists(
                pop.get((category, region), ()),
                edges.get((anchor,), ()),
                excluded,
                "favorite",
                POOL_SIZE,
                seen,
            )
            scores = base.favorite_scores(popular, similar, personal)
            # Избранное проверяем как отдельный источник, вне зависимости от места в общей истории.
            favorites = sorted(
                (row for row in seen if row[3] is not None and row[0] not in excluded),
                key=lambda row: (-row[3], row[0]),
            )[:POOL_SIZE]
            ranks = (
                {item: rank for rank, item in enumerate(items, 1)}
                for items in (
                    popular,
                    [row[0] for row in similar],
                    [row[0] for row in personal],
                    [row[0] for row in favorites],
                )
            )
            pop_rank, i2i_rank, personal_rank, favorite_rank = ranks
            transitions = dict(similar)
            pool = sorted(scores, key=lambda item: (-scores[item], item))[:POOL_SIZE]
            targets = (
                set(coverage.get((request,), ())) if coverage is not None else set()
            )
            if targets:
                union = set()
                for index, items in enumerate(
                    (pop_rank, i2i_rank, personal_rank, favorite_rank)
                ):
                    recall[index] += len(targets.intersection(items)) / len(targets)
                    union.update(items)
                recall[4] += len(targets.intersection(union)) / len(targets)
                recall[5] += len(targets.intersection(pool)) / len(targets)
            for item in pool:
                positions = [
                    source.get(item)
                    for source in (pop_rank, i2i_rank, personal_rank, favorite_rank)
                ]
                writer.writerow(
                    (
                        request,
                        item,
                        scores[item],
                        *positions,
                        transitions.get(item, 0),
                        sum(position is not None for position in positions[:3]),
                    )
                )
    db.execute(
        """create temp table pool(request_id varchar,item_id integer,favorite_score double,
               pop_rank smallint,i2i_rank smallint,personal_rank smallint,favorite_rank smallint,
               transition_count integer,source_count smallint)"""
    )
    db.execute("copy pool from ? (header true, null '')", [str(path)])
    path.unlink()
    if coverage:
        print(
            "source recall pop,i2i,personal,favorites,union,pool",
            [round(value / len(coverage), 6) for value in recall],
            flush=True,
        )


def feature_tables(db, cutoff):
    # Читаем три дня один раз. Все признаки и агрегаты строятся до присоединения меток.
    db.execute(f"""create temp table recent as select user_id,item_id,event_type,
        event_time_offset_us t from past where event_time_offset_us > {cutoff-3*DAY}""")
    db.execute(
        """create temp table candidate_pairs as select distinct q.user_id,p.item_id
        from pool p join q using(request_id)"""
    )
    db.execute(
        f"""create temp table pair_stats as select user_id,item_id,
        count(*) filter(where event_type='view') pair_views,
        count(*) filter(where event_type='favorite') pair_favorites,
        ({cutoff}-min(t) filter(where event_type='view'))/{DAY} first_view_age,
        ({cutoff}-max(t) filter(where event_type='view'))/{DAY} last_view_age,
        ({cutoff}-max(t) filter(where event_type='favorite'))/{DAY} last_favorite_age
        from recent semi join candidate_pairs using(user_id,item_id) group by user_id,item_id"""
    )
    db.execute(
        f"""create temp table item_stats as select item_id,
        count(*) filter(where event_type='view') item_views,
        count(distinct user_id) filter(where event_type='view') item_viewers,
        count(*) filter(where event_type='favorite') item_favorites,
        count(*) filter(where event_type='first_text_message') item_contacts,
        count(*) filter(where t>{cutoff-DAY}) item_events_1d,
        count(*) item_events_3d, ({cutoff}-max(t))/{DAY} item_age
        from recent semi join (select item_id from pool) using(item_id) group by item_id"""
    )
    db.execute(f"""create temp table user_stats as select user_id,
        count(*) filter(where event_type='view') user_views,
        count(distinct item_id) filter(where event_type='view') user_viewed_items,
        count(*) filter(where event_type='favorite') user_favorites,
        count(*) filter(where event_type='first_text_message') user_contacts,
        count(*) filter(where t>{cutoff-DAY}) user_events_1d
        from recent semi join q using(user_id) group by user_id""")


def export_features(db, path, historical):
    labels = (
        "left join labels l on p.request_id=l.request_id and p.item_id=l.item_id"
        if historical
        else ""
    )
    target = "(l.item_id is not null)::tinyint" if historical else "0::tinyint"
    db.execute(
        f"""copy (
        select p.*, {target} target,
            coalesce(pair_views,0) pair_views,coalesce(pair_favorites,0) pair_favorites,
            first_view_age,last_view_age,last_favorite_age,
            coalesce(item_views,0) item_views,coalesce(item_viewers,0) item_viewers,
            coalesce(item_favorites,0) item_favorites,coalesce(item_contacts,0) item_contacts,
            coalesce(item_events_1d,0) item_events_1d,coalesce(item_events_3d,0) item_events_3d,item_age,
            coalesce(item_contacts,0)/(10+coalesce(item_viewers,0)) contact_rate,
            coalesce(item_favorites,0)/(10+coalesce(item_viewers,0)) favorite_rate,
            coalesce(user_views,0) user_views,coalesce(user_viewed_items,0) user_viewed_items,
            coalesce(user_favorites,0) user_favorites,coalesce(user_contacts,0) user_contacts,
            coalesce(user_events_1d,0) user_events_1d,
            coalesce(n.msgs,0) message_transitions,coalesce(n.transition_users,0) transition_users,
            coalesce(c.location_id=a.location_id,false)::tinyint same_location
        from pool p join q on p.request_id=q.request_id
        left join pair_stats t on q.user_id=t.user_id and p.item_id=t.item_id
        left join item_stats i on p.item_id=i.item_id left join user_stats u on q.user_id=u.user_id
        left join neighbors n on q.anchor_item_id=n.anchor and p.item_id=n.item_id
        left join active c on p.item_id=c.item_id left join active a on q.anchor_item_id=a.item_id
        {labels}
        order by p.request_id,p.favorite_score desc,p.item_id
        ) to ? (format parquet)""",
        [str(path)],
    )


def prepare_slice(data, folder, day, cutoff=0, activity="catalog"):
    start = time.perf_counter()
    historical = day is not None
    split = -day * DAY if historical else cutoff
    args = SimpleNamespace(
        cutoff=split + DAY if historical else split,
        validate=historical,
        activity=activity,
        extra=False,
    )
    with base.connect(data) as db:
        base.prepare(db, args)
        path = folder / (f"day{day}.parquet" if historical else "inference.parquet")
        build_pool(db, split, folder / "pool.csv")
        feature_tables(db, split)
        export_features(db, path, historical)
        if historical:
            db.execute(
                "copy (select * from labels order by request_id,item_id) to ? (format parquet)",
                [str(folder / f"labels{day}.parquet")],
            )
        print(
            "slice",
            day,
            "seconds",
            round(time.perf_counter() - start, 2),
            "queries",
            db.execute("select count(*) from q").fetchone()[0],
            flush=True,
        )
    return path
