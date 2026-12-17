import argparse
from pathlib import Path

from recommend import connect


def audit(folder):
    db = connect(folder)
    for table, key in (
        ("catalog", "item_id"),
        ("requests", "request_id"),
        ("requests_extra", "request_id"),
        ("history", None),
    ):
        if table not in {r[0] for r in db.execute("show tables").fetchall()}:
            continue
        columns = db.table(table).columns
        print(table, list(zip(columns, map(str, db.table(table).types))), flush=True)
        nulls = ", ".join(f"count(*)-count({c})" for c in columns)
        print(
            "rows, nulls:",
            db.execute(f"select count(*),{nulls} from {table}").fetchone(),
        )
        if key:
            print(
                "duplicate keys:",
                db.execute(
                    f"select count(*)-count(distinct {key}) from {table}"
                ).fetchone(),
            )
        if table.startswith("requests"):
            print(
                "time range, missing anchors:",
                db.execute(f"""select min(anchor_view_offset_us),
                max(anchor_view_offset_us),count(*) filter(where item_id is null) from {table}
                left join catalog on anchor_item_id=item_id""").fetchone(),
            )
        if table == "history":
            print(
                db.execute(
                    """select event_type,count(*),min(event_time_offset_us),max(event_time_offset_us)
                from history group by event_type order by event_type"""
                ).fetchall()
            )
            # Считаем дубли частями: весь журнал не помещается в оперативную память.
            duplicates = 0
            for bucket in range(8):
                duplicates += db.execute(f"""select coalesce(sum(n-1),0) from
                    (select *,count(*) n from history where user_id%8 in ({bucket}, {-bucket})
                    group by all having count(*)>1)""").fetchone()[0]
            print("duplicate rows:", duplicates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    audit(parser.parse_args().data)
