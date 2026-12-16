import unittest

from routine_graph.dashboard import build_graph
from routine_graph.database.sqlite_controller import Database


class BuildGraphTests(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        c = self.db.connection
        events = [(1, "A1", "DAY1", 0, "coffee"), (2, "A1", "DAY1", 1, "email"), (3, "A1", "DAY2", 0, "coffee"),
                  (4, "A1", "DAY2", 1, "stretch"), (5, "A1", "DAY2", 2, "nap"), (9, "B2", "DAY1", 0, "walk")]
        c.executemany("INSERT INTO events (event_id,participant,day,event_index,label,description,start_time,end_time) "
                      "VALUES (?,?,?,?,?,'d','08:00:00','08:10:00')", events)
        c.execute("INSERT INTO habits (habit_id,label,description,event_ids,participant,observation_count,day_count) "
                  "VALUES (0,'coffee','d','[1,3]','A1',2,2)")
        c.executemany("INSERT INTO sequences VALUES (?,?,?,0,2,?,'08:00:00','08:20:00',0)",
                      [(10, "A1", "DAY1", "[1,2]"), (11, "A1", "DAY2", "[3,4]")])
        c.execute("INSERT INTO routines (routine_id,label,description,sequence_ids,participant,observation_count,day_count) "
                  "VALUES (0,'morning','d','[10,11]','A1',2,2)")

    def tearDown(self):
        self.db.close()

    def test_three_levels_for_one_participant(self):
        graph = build_graph(self.db, "A1")
        levels = {n["id"]: n["level"] for n in graph["nodes"]}
        self.assertEqual(sorted(levels), ["activity:1", "activity:2", "activity:3", "activity:4", "activity:5",
                                          "habit:0", "routine:0"])
        edges = {(e["source"], e["target"], e["relation"]): e.get("weight") for e in graph["edges"]}
        self.assertEqual(edges, {
            ("habit:0", "activity:1", "occurrence"): None, ("habit:0", "activity:3", "occurrence"): None,
            # coffee occurs in both routine sequences, so the routine reaches it through the habit twice
            ("routine:0", "habit:0", "contains"): 2,
            # step activities outside any habit hang directly off the routine
            ("routine:0", "activity:2", "step"): None, ("routine:0", "activity:4", "step"): None,
        })


if __name__ == "__main__":
    unittest.main()
