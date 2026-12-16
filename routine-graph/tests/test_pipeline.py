import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from routine_graph.agent.summarize_agent import Summary
from routine_graph.database.indexes import load_indexes
from routine_graph.ingestion.ingest import IngestionPipeline, build_contiguous_subsequences
from routine_graph.ingestion.routine_clustering import RoutineCluster, dynamic_time_warping
from routine_graph.models import temporal_vector


class FixtureEmbedder:
    fingerprint = 'fixture-v1'
    configuration = {'provider': 'fixture', 'model': 'fixture-v1', 'dimensions': 4, 'base_url': None}

    def __init__(self):
        self.texts = []

    def embed_texts(self, texts):
        self.texts.extend(texts)
        vectors = []
        for text in texts:
            vector = np.array([float(word in text.lower()) for word in ('coffee', 'dishes', 'working', 'walking')])
            if not vector.any():
                vector[-1] = 1
            vectors.append(vector / np.linalg.norm(vector))
        return vectors

    def embed_query(self, query):
        return self.embed_texts([query])[0]

    def close(self):
        pass


class FixtureSummarizer:
    def summarize_events(self, events):
        return Summary(label=events[0]['label'], description=events[0]['description'])

    def summarize_sequences(self, sequences):
        return Summary(label='morning routine', description=' then '.join(event['label'] for event in sequences[0]))


def activity(label='drinking coffee', start='08:00:00', end='08:10:00', **extra):
    return {'label': label, 'description': f'The participant is {label}.', 'start_time': start, 'end_time': end, **extra}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.embedder = FixtureEmbedder()
        self.pipeline = IngestionPipeline(db_path=str(self.root / 'graph.db'), index_path=str(self.root / 'events.faiss'),
            embedder=self.embedder, summarize_agent=FixtureSummarizer(), habit_min_samples=2, routine_min_samples=2,
            habit_eps=0.1, routine_eps=0.1)
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.pipeline.close)

    def write_day(self, day, events=None, participant='A1_JAKE'):
        path = self.root / f'persistent_event_{participant}_{day}.json'
        if events is None:
            events = [activity(), activity('washing dishes', '08:15:00', '08:25:00')]
        path.write_text(json.dumps(events))
        return str(path)

    def test_profiles_preserve_evidence_and_cyclical_time(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.assertEqual(self.pipeline.run(paths), (4, 2))
        self.assertEqual(len(self.pipeline.db.get_habits()), 2)
        self.assertEqual(len(self.pipeline.db.get_routines()), 1)
        for habit in self.pipeline.db.records('habit'):
            self.assertEqual(habit['day_count'], 2)
            self.assertEqual(habit['observation_count'], 2)
            self.assertEqual(habit['metadata']['weekday_counts'], {})
            self.assertEqual(len(self.pipeline.db.get_edges('habit', habit['habit_id'])), 2)
        routine = self.pipeline.db.get_routines()[0]
        edges = self.pipeline.db.get_edges('routine', routine[0])
        self.assertEqual([edge['position'] for edge in edges], [0, 1, 0, 1])
        coffee = np.eye(2)[0]
        before = temporal_vector(coffee, '23:55:00', '23:59:00')
        after = temporal_vector(coffee, '00:05:00', '00:09:00')
        opposite = temporal_vector(coffee, '11:55:00', '11:59:00')
        self.assertGreater(before @ after, 0.99)
        self.assertLess(before @ opposite, 0.5)

    def test_single_day_and_overlapping_windows_are_not_recurrence(self):
        path = self.write_day('DAY1', [activity() for _ in range(6)])
        self.pipeline.run([path])
        self.assertEqual(self.pipeline.db.get_habits(), [])
        self.assertEqual(self.pipeline.db.get_routines(), [])
        self.assertTrue(all(row[8] == -1 for row in self.pipeline.db.get_events()))

    def test_participants_are_clustered_separately(self):
        paths = [self.write_day(day, participant=person) for person in ('A1_JAKE', 'A2_ALICE') for day in ('DAY1', 'DAY2')]
        self.pipeline.run(paths)
        habits = self.pipeline.db.records('habit')
        self.assertEqual(len(habits), 4)
        for habit in habits:
            people = {self.pipeline.db.get_node('activity', id_)['participant'] for id_ in habit['event_ids']}
            self.assertEqual(people, {habit['participant']})
        self.assertEqual(len(self.pipeline.db.get_routines()), 2)

    def test_corrected_input_removes_stale_events_vectors_and_profiles(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.pipeline.run(paths)
        old_ids = [row[0] for row in self.pipeline.db.get_events()]
        self.embedder.texts.clear()
        paths[1] = self.write_day('DAY2', [activity()])
        self.pipeline.run([paths[1]])
        ids = [row[0] for row in self.pipeline.db.get_events()]
        self.assertEqual(ids, old_ids[:3])
        self.assertEqual(len(self.pipeline.db.get_habits()), 1)
        self.assertEqual(self.pipeline.db.get_routines(), [])
        self.assertEqual(self.pipeline.db.vectors('activity')[0], ids)
        self.assertEqual(self.pipeline.indexes['activity'].index.ntotal, 3)
        self.assertEqual(len(self.embedder.texts), 1)  #only the surviving profile is embedded

    def test_failure_rolls_back_whole_snapshot(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.pipeline.run(paths)
        before = self.pipeline.db.get_events()
        revision = self.pipeline.db.setting('revision')
        class FailingSummary(FixtureSummarizer):
            def summarize_events(self, events):
                raise RuntimeError('simulated chat failure')
        self.pipeline.summarize_agent = FailingSummary()
        self.write_day('DAY2', [activity(description='Changed coffee observation')])
        with self.assertRaisesRegex(RuntimeError, 'simulated chat failure'):
            self.pipeline.run([paths[1]])
        self.assertEqual(self.pipeline.db.get_events(), before)
        self.assertEqual(self.pipeline.db.setting('revision'), revision)
        self.assertEqual(len(self.pipeline.db.get_routines()), 1)

    def test_empty_recording_and_index_recovery(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.pipeline.run(paths)
        (self.root / 'events.faiss').unlink()
        recovered = load_indexes(self.pipeline.db, str(self.root / 'events.faiss'))
        self.assertEqual(recovered['activity'].index.ntotal, 4)
        for day in ('DAY1', 'DAY2'):
            self.write_day(day, [])
        self.pipeline.run(paths)
        self.assertEqual(self.pipeline.db.get_events(), [])
        self.assertEqual(self.pipeline.db.get_habits(), [])
        self.assertEqual(self.pipeline.indexes['activity'].index.ntotal, 0)

    def test_dates_and_optional_context_are_preserved(self):
        paths = [self.write_day('DAY1', [activity(date='2026-11-02', location='kitchen', interacted_objects=['mug'])]),
                 self.write_day('DAY2', [activity(date='2026-11-03', location='kitchen')])]
        self.pipeline.run(paths)
        self.assertEqual(self.pipeline.db.records('activity')[0]['metadata']['location'], 'kitchen')
        stats = self.pipeline.db.records('habit')[0]['metadata']
        self.assertEqual(stats['weekday_counts'], {'Monday': 1, 'Tuesday': 1})

    def test_invalid_input_and_candidate_limit_do_not_publish(self):
        bad = self.write_day('DAY1', [activity(start='25:00:00')])
        with self.assertRaises(ValueError):
            self.pipeline.run([bad])
        self.assertEqual(self.pipeline.db.get_events(), [])
        good = self.write_day('DAY1')
        self.pipeline.max_routine_candidates = 0
        self.pipeline.run([good])
        revision = self.pipeline.db.setting('revision')
        self.pipeline.max_routine_candidates = 1
        self.write_day('DAY1', [activity() for _ in range(4)])
        with self.assertRaisesRegex(ValueError, 'routine candidates'):
            self.pipeline.run([good])
        self.assertEqual(self.pipeline.db.setting('revision'), revision)

    def test_window_limit_and_dtw_order(self):
        self.pipeline.run([self.write_day('DAY1', [activity() for _ in range(6)])])
        rows = self.pipeline.db.get_events()
        self.assertEqual(len(build_contiguous_subsequences(rows)), 14)
        self.assertEqual(len(build_contiguous_subsequences(rows, 0)), 15)
        ordered = np.eye(3)
        self.assertAlmostEqual(dynamic_time_warping(ordered, ordered)[1], 1)
        self.assertLess(dynamic_time_warping(ordered, ordered[::-1])[1], 0.8)
        for invalid in (np.zeros((2, 3)), np.empty((0, 3)), np.full((2, 3), np.nan)):
            with self.assertRaises(ValueError):
                dynamic_time_warping(ordered, invalid)

    def test_overlapping_stretches_of_one_occurrence_are_not_neighbours(self):
        # Day 1 has activities 1-4, day 2 activities 5-8, all the same coffee -> dishes pattern.
        pattern = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        sequences = [pattern, pattern, pattern, pattern]
        same_day = [[1, 2], [2, 3], [1, 2, 3], [2, 3, 4]]  # every pair shares activity 2
        clusters = RoutineCluster(sequences, [0, 1, 2, 3], eps=0.1, min_samples=2, activity_ids=same_day)
        self.assertEqual(clusters.distance_matrix[0, 1], 2.0)
        self.assertEqual(set(clusters.labels), {-1})  # one occurrence cut four ways is not a routine
        repeated = [[1, 2], [3, 4], [5, 6], [7, 8]]  # four separate occurrences
        clusters = RoutineCluster(sequences, [0, 1, 2, 3], eps=0.1, min_samples=2, activity_ids=repeated)
        self.assertEqual(set(clusters.labels), {0})
        self.assertEqual(set(RoutineCluster(sequences, [0, 1, 2, 3], eps=0.1, min_samples=2).labels), {0})  # old behaviour without ids

    def test_temporal_clustering_separates_evening_and_wraps_midnight(self):
        paths = [self.write_day(day, [activity(), activity(start='20:00:00', end='20:10:00')]) for day in ('DAY1', 'DAY2')]
        self.pipeline.run(paths)
        self.assertEqual(len(self.pipeline.db.get_habits()), 2)
        self.write_day('DAY1', [activity(start='23:55:00', end='23:59:00')])
        self.write_day('DAY2', [activity(start='00:05:00', end='00:09:00')])
        self.pipeline.run(paths)
        self.assertEqual(len(self.pipeline.db.get_habits()), 1)

    def test_full_day_is_the_sequence_and_timeline_boundary(self):
        self.pipeline.max_sequence_length = 0
        paths = [
            self.write_day('DAY1', [
                activity(start='23:40:00', end='23:45:00', date='2026-11-02'),
                activity('working', '23:46:00', '23:50:00', date='2026-11-02'),
                activity('washing dishes', '23:55:00', '00:05:00', date='2026-11-02'),
            ]),
            self.write_day('DAY2', [
                activity(start='00:10:00', end='00:15:00', date='2026-11-03'),
                activity('working', '00:20:00', '00:30:00', date='2026-11-03'),
            ]),
            self.write_day('DAY1', [
                activity('walking', '23:50:00', '23:55:00', date='2026-11-02'),
                activity('working', '23:59:00', '00:04:00', date='2026-11-02'),
            ], participant='A2_ALICE'),
        ]
        self.assertEqual(self.pipeline.run(paths), (7, 5))
        events = self.pipeline.db.get_events()
        lookup = {event[0]: event for event in events}
        groups = {}
        for event in events:
            groups.setdefault((event[1], event[2]), []).append(event[0])

        for maximum in (0, None, 100):
            with self.subTest(maximum=maximum):
                sequences = build_contiguous_subsequences(events, maximum)
                self.assertEqual(len(sequences), 5)
                for participant, day, _, length, members, _, _ in sequences:
                    ids = json.loads(members)
                    self.assertEqual(len(ids), length)
                    self.assertTrue(all((lookup[id_][1], lookup[id_][2]) == (participant, day) for id_ in ids))
                for (participant, day), ids in groups.items():
                    self.assertTrue(any(row[0:2] == (participant, day) and json.loads(row[4]) == ids for row in sequences))

        for sequence in self.pipeline.db.get_sequences():
            ids = json.loads(sequence[5])
            self.assertTrue(all((lookup[id_][1], lookup[id_][2]) == sequence[1:3] for id_ in ids))
        for ids in groups.values():
            self.assertIsNone(self.pipeline.db.adjacent_activity(ids[0], 'before'))
            self.assertIsNone(self.pipeline.db.adjacent_activity(ids[-1], 'after'))
            for first, second in zip(ids, ids[1:]):
                self.assertEqual(self.pipeline.db.adjacent_activity(first, 'after'), second)

    def test_model_dimension_change_rebuilds_all_three_indexes(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.pipeline.run(paths)
        class FiveDimensional(FixtureEmbedder):
            fingerprint = 'fixture-five'
            configuration = {'provider': 'fixture', 'model': 'fixture-five', 'dimensions': 5, 'base_url': None}
            def embed_texts(self, texts):
                return [np.append(vector, 0) for vector in super().embed_texts(texts)]
        self.pipeline.embedder = FiveDimensional()
        self.pipeline.run([])
        self.assertEqual(self.pipeline.db.setting('embedding_dimension'), 5)
        self.assertTrue(all(index.index.d == 5 for index in self.pipeline.indexes.values()))
        self.assertTrue(all(len(vector) == 5 for vector in self.pipeline.db.vectors('activity')[1]))

    def test_cache_write_failure_recovers_from_committed_sqlite(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        self.pipeline.run(paths)
        before = self.pipeline.db.setting('revision')
        self.write_day('DAY2', [activity()])
        with patch('routine_graph.ingestion.ingest.load_indexes', side_effect=OSError('simulated disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                self.pipeline.run([paths[1]])
        self.assertNotEqual(self.pipeline.db.setting('revision'), before)
        recovered = load_indexes(self.pipeline.db, self.pipeline.index_path)
        self.assertEqual(recovered['activity'].index.ntotal, 3)
        self.assertEqual(recovered['routine'].index.ntotal, 0)


if __name__ == '__main__':
    unittest.main()
