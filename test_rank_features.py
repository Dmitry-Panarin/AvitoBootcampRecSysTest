import tempfile
import unittest
from pathlib import Path

import duckdb

from pointwise import load_slice
from rank_features import DAY, prepare_slice


class RankingFeaturesTests(unittest.TestCase):
    def test_future_message_changes_only_target(self):
        with tempfile.TemporaryDirectory() as directory, duckdb.connect() as db:
            folder = Path(directory)
            db.execute(
                """create table events(user_id integer,item_id integer,event_type varchar,
                event_time_offset_us bigint,microcat_id integer,region_id integer,location_id integer)"""
            )
            db.execute(f"""insert into events values
                (1,1,'view',{-DAY-3000000},1,2,3),(1,-2,'favorite',{-DAY-1000000},1,2,3),
                (2,1,'view',{-DAY-3000000},1,2,3),(2,-2,'view',{-DAY-1000000},1,2,3)""")
            history_path = folder / "history.parquet"
            db.execute("copy events to ? (format parquet)", [str(history_path)])
            path = prepare_slice(folder, folder, 1)
            before, names = load_slice([path])
            db.execute(
                f"insert into events values (1,-2,'first_text_message',{-DAY+1000000},1,2,3)"
            )
            db.execute("copy events to ? (format parquet)", [str(history_path)])
            after, _ = load_slice([prepare_slice(folder, folder, 1)])
            self.assertTrue(
                before.drop(columns="target").equals(after.drop(columns="target"))
            )
            self.assertEqual(int(before.target.sum()), 0)
            positive = after[after.target == 1].iloc[0]
            self.assertEqual(
                (positive.item_id, positive.pair_favorites, positive.transition_users),
                (-2, 1, 1),
            )
            self.assertTrue({"request_id", "item_id", "target"}.isdisjoint(names))
