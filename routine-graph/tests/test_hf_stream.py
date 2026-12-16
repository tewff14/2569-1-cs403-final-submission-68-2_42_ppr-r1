import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from persistent_memory.egolife_hf_stream import ParticipantExtractor, ParticipantRunner, remote_inventory, repo_path
from persistent_memory.extract_egolife import Batch, ChunkActivities, Ongoing, build_batches


class FakeApi:
    def __init__(self, names):
        self.names = names

    def list_repo_tree(self, repo, **kwargs):
        return [SimpleNamespace(path=name, size=1000 + i) for i, name in enumerate(self.names)]


class HfStreamTests(unittest.TestCase):
    def test_inventory_reads_starts_from_names_and_shortens_clips_before_the_next(self):
        names = ['A2_ALICE/DAY1/DAY1_A2_ALICE_11000000.mp4', 'A2_ALICE/DAY1/DAY1_A2_ALICE_11003000.mp4',
                 'A2_ALICE/DAY1/DAY1_A2_ALICE_11003800.mp4', 'A2_ALICE/DAY1/DAY1_A2_ALICE_11100000.mp4',
                 'A2_ALICE/DAY2/DAY2_A2_ALICE_09000000.mp4', 'A2_ALICE/DAY1/.hidden.mp4', 'A2_ALICE/README.md']
        sources = remote_inventory(FakeApi(names), 'A2_ALICE', 'abc123')
        self.assertEqual([(s.day, s.start, s.duration) for s in sources],
                         [('DAY1', 39600, 30), ('DAY1', 39630, 8), ('DAY1', 39638, 30), ('DAY1', 40200, 30), ('DAY2', 32400, 30)])
        self.assertEqual(repo_path(sources[0]), 'A2_ALICE/DAY1/DAY1_A2_ALICE_11000000.mp4')
        self.assertIn('@abc123/', sources[0].path)
        groups = build_batches(sources)
        self.assertEqual([len(b.sources) for b in groups['DAY1']], [3, 1])  # the 10-minute gap starts a new window

    def test_unexpected_filename_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            remote_inventory(FakeApi(['A2_ALICE/DAY1/DAY2_A2_ALICE_11000000.mp4']), 'A2_ALICE', 'abc')

    def test_subject_is_the_streamed_participant(self):
        seen = []
        def respond(request):
            seen.append(json.loads(request.content))
            result = {'on_going_activities': [{'label': 'working', 'description': 'Working.', 'start_time': '08:00:00'}], 'add_ended_activities': []}
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(result)}, 'finish_reason': 'stop'}]})
        with tempfile.TemporaryDirectory() as folder, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            video = Path(folder) / 'v.mp4'
            video.write_bytes(b'v')
            source = SimpleNamespace(start=28800, duration=30)
            batch = Batch('DAY1', 0, (source,))
            ParticipantExtractor('A3_TASHA', 'gemma4-12b-it', 'http://localhost:8000/v1', 'EMPTY', client=client).infer(batch, [], video, None, 28830)
        text = seen[0]['messages'][1]['content'][0]['text']
        self.assertIn('"subject": "A3_TASHA"', text)
        self.assertNotIn('A1_JAKE', text)

    def test_network_drop_is_waited_out(self):
        calls = []
        def respond(request):
            calls.append(1)
            if len(calls) == 1:
                raise httpx.ConnectError('nodename nor servname provided')
            return httpx.Response(200, json={'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]})
        with httpx.Client(transport=httpx.MockTransport(respond)) as client, patch('persistent_memory.egolife_hf_stream.time.sleep') as sleep:
            extractor = ParticipantExtractor('A2_ALICE', 'gemma4-12b-it', 'http://localhost:8000/v1', 'EMPTY', client=client)
            reply, _, _ = extractor.complete({'messages': [], 'model': 'x'})
        self.assertEqual((reply, len(calls), sleep.call_count), ('{}', 2, 1))

    def test_runner_names_event_files_after_participant(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clip = root / 'c.mp4'
            clip.write_bytes(b'x')
            source = SimpleNamespace(path=str(clip), day='DAY1', start=28800, duration=30)
            class Fake:
                def infer(self, batch, ongoing, video, audio, end, not_before=None):
                    return ChunkActivities(on_going_activities=[Ongoing(label='working', description='Working.', start_time='08:00:00')], add_ended_activities=[]), {}
                def close(self):
                    pass
            def media(batch, directory):
                (directory / 'v.mp4').write_bytes(b'v')
                return directory / 'v.mp4', None, batch.end
            runner = ParticipantRunner('A4_LUCIA', root / 'out', {'DAY1': [Batch('DAY1', 0, (source,))]}, {'x': 1},
                                       workers=1, infer_factory=Fake, media_builder=media)
            runner.run()
            self.assertEqual(sorted(p.name for p in (root / 'out/events').iterdir()), ['persistent_event_A4_LUCIA_DAY1.json'])


if __name__ == '__main__':
    unittest.main()
