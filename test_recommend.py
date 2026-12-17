import math
import unittest
from types import SimpleNamespace

import duckdb

from recommend import DAY, metrics, personal_history, prepare, rank


class MetricTests(unittest.TestCase):
    def test_short_and_missing(self):
        self.assertEqual(metrics([], {1}), (0, 0))
        self.assertEqual(metrics([1], set()), (0, 0))
        self.assertEqual(metrics([-2], {-2}), (1, 1))
        recall, ndcg = metrics([7, -2], {-2, 3})
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, 0.38685280723454163)

    def test_boundaries(self):
        ids = list(range(1, 102))
        recall, ndcg = metrics(ids, {10, 11, 100, 101})
        self.assertEqual(recall, 0.75)
        self.assertAlmostEqual(ndcg, 1 / math.log2(11) / 2.5616063116448506)
        self.assertEqual(metrics(ids, set(ids)), (100 / 101, 1))

    def test_duplicate_fails(self):
        with self.assertRaises(ValueError):
            metrics([1, 1], {1})


class CutoffTests(unittest.TestCase):
    def test_future_changes_only_labels(self):
        db = duckdb.connect()
        db.execute(
            """create table history(user_id int,item_id int,event_type varchar,
                   event_time_offset_us bigint,microcat_id int,region_id int,location_id int default 1)"""
        )
        db.execute(
            """insert into history(user_id,item_id,event_type,event_time_offset_us,microcat_id,region_id) values
            (1,-1,'view',-100,1,1),(1,-2,'favorite',-90,1,1),
            (1,3,'first_text_message',0,1,1),(2,4,'view',-80,2,1),
            (2,5,'view',-80,1,2),(2,6,'view',-80,1,1)"""
        )
        args = SimpleNamespace(validate=True, cutoff=DAY)
        prepare(db, args)
        tables = ("active", "q", "contacts", "popular", "neighbors")
        before = [db.execute(f"from {name} order by all").fetchall() for name in tables]
        personal = personal_history(db, 0)
        db.execute(
            f"""insert into history(user_id,item_id,event_type,event_time_offset_us,microcat_id,region_id) values
            (1,-2,'first_text_message',{DAY},1,1),(1,3,'first_text_message',1,1,1),
            (1,4,'first_text_message',1,2,1),(1,5,'first_text_message',1,1,2),
            (1,6,'first_text_message',{DAY+1},1,1),(1,7,'view',1,1,1),
            (1,-1,'first_text_message',1,1,1),(1,-2,'favorite',2,3,3)"""
        )
        for name in (*tables, "queries", "labels"):
            db.execute(f"drop table {name}")
        db.execute("drop view past")
        prepare(db, args)
        self.assertEqual(
            before,
            [db.execute(f"from {name} order by all").fetchall() for name in tables],
        )
        self.assertEqual(personal, personal_history(db, 0))
        self.assertEqual(
            db.execute("select item_id from labels where request_id='1_-1'").fetchall(),
            [(-2,)],
        )
        self.assertEqual(
            rank([-1, 3, -2], [], {-1, 3}, "favorite", 100, personal[1, 1, 1]), [-2]
        )
        db.close()


if __name__ == "__main__":
    unittest.main()
