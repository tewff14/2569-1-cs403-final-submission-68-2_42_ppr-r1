import base64
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

from persistent_memory.extract_egolife import (
    Batch, ChunkActivities, Ended, ExtractionRunner, GemmaExtractor, Ongoing, Source,
    build_batches, clock, validate_response,
    remove_previous_results, run_lock,
)


class RawExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.calls = []

    def source(self, day, index, start):
        path = self.root / f'{day}-{index}.mp4'
        path.write_bytes(b'raw-video')
        stat = path.stat()
        return Source(str(path), day, start, 30, stat.st_size, stat.st_mtime_ns)

    def media(self, batch, directory):
        video = directory / 'video.mp4'
        audio = directory / 'audio.mp3'
        video.write_bytes(b'compressed-video')
        audio.write_bytes(b'compressed-audio')
        return video, audio, batch.end

    def extractor(self):
        calls = self.calls
        class Fake:
            def infer(self, batch, ongoing, video, audio, end, not_before=None):
                calls.append((batch.day, batch.index, list(ongoing)))
                current = ongoing or [{'label':'working', 'description':'Working on a laptop.', 'start_time':clock(batch.start)}]
                return ChunkActivities(on_going_activities=[Ongoing(**item) for item in current], add_ended_activities=[]), {}
            def close(self):
                pass
        return Fake()

    def runner(self, groups, **kwargs):
        return ExtractionRunner(self.root / 'output', groups, {'fixture':'same-inputs'}, workers=1,
            infer_factory=self.extractor, media_builder=self.media, **kwargs)

    def test_resume_keeps_ongoing_state_without_reprocessing_or_losing_last_activity(self):
        groups = {
            'DAY1': [Batch('DAY1',0,(self.source('DAY1',0,28800),)), Batch('DAY1',1,(self.source('DAY1',1,28830),))],
            'DAY2': [Batch('DAY2',0,(self.source('DAY2',0,36000),))],
        }
        with redirect_stdout(io.StringIO()):
            first = self.runner(groups,max_batches=1).run()
            self.assertEqual(first['status'],'partial')
            self.assertEqual(first['source_clips_done'],1)
            result = self.runner(groups).run()
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['source_clips_done'],3)
        self.assertEqual([(day,index) for day,index,_ in self.calls],[('DAY1',0),('DAY1',1),('DAY2',0)])
        self.assertEqual(self.calls[1][2][0]['start_time'],'08:00:00')
        self.assertEqual(self.calls[2][2],[])
        day1=json.loads((self.root/'output/events/persistent_event_A1_JAKE_DAY1.json').read_text())
        self.assertEqual(len(day1),1)
        self.assertEqual((day1[0]['start_time'],day1[0]['end_time']),('08:00:00','08:01:00'))
        self.assertFalse(day1[0]['end_observed'])
        with redirect_stdout(io.StringIO()):
            self.runner(groups).run()
        self.assertEqual(len(self.calls),3)

    def test_recording_gap_closes_observation_without_fabricating_continuity(self):
        groups={'DAY1':[Batch('DAY1',0,(self.source('DAY1',0,28800),)), Batch('DAY1',1,(self.source('DAY1',1,29400),))]}
        with redirect_stdout(io.StringIO()):
            self.runner(groups).run()
        events=json.loads((self.root/'output/events/persistent_event_A1_JAKE_DAY1.json').read_text())
        self.assertEqual(len(events),2)
        self.assertEqual(events[0]['end_reason'],'recording_gap')
        self.assertEqual(events[0]['end_time'],'08:00:30')
        self.assertEqual(events[1]['start_time'],'08:10:00')
        self.assertEqual(self.calls[1][2],[])

    def test_failed_model_call_does_not_advance_coverage(self):
        groups={'DAY1':[Batch('DAY1',0,(self.source('DAY1',0,28800),))]}
        runner=self.runner(groups)
        class Failure:
            def infer(self,*args):
                raise RuntimeError('simulated model failure')
            def close(self):
                pass
        runner.infer_factory=Failure
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError,'DAY1 window 0: simulated model failure'):
            runner.run()
        self.assertEqual(runner.status()['source_clips_done'],0)
        with redirect_stdout(io.StringIO()):
            result=self.runner(groups).run()
        self.assertEqual(result['source_clips_done'],1)
        self.assertEqual(result['events'],1)

    def test_windows_stop_at_day_and_recording_gap_boundaries(self):
        sources=[self.source('DAY1',0,28800),self.source('DAY1',1,28830),self.source('DAY1',2,29400),
                 self.source('DAY2',0,28800)]
        groups=build_batches(sources,60)
        self.assertEqual([len(batch.sources) for batch in groups['DAY1']],[2,1])
        self.assertEqual(len(groups['DAY2']),1)
        self.assertEqual(groups['DAY1'][0].end,28860)

    def test_gemma_request_contains_compressed_video_and_audio_without_server_overrides(self):
        source=self.source('DAY1',0,28800)
        batch=Batch('DAY1',0,(source,))
        video,audio,end=self.media(batch,self.root)
        seen=[]
        def respond(request):
            payload=json.loads(request.content)
            seen.append(payload)
            result={'on_going_activities':[{'label':'working','description':'Working on a laptop.','start_time':'08:00:00'}],
                    'add_ended_activities':[]}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(result)},'finish_reason':'stop'}],
                                          'usage':{'prompt_tokens':100}})
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            model=GemmaExtractor('gemma4-12b-it','http://localhost:8000/v1','EMPTY',client=client)
            result,usage=model.infer(batch,[],video,audio,end)
        self.assertEqual(result.on_going_activities[0].label,'working')
        self.assertEqual(usage['prompt_tokens'],100)
        self.assertEqual(seen[0]['model'],'gemma4-12b-it')
        self.assertNotIn('media_io_kwargs',seen[0])
        content=seen[0]['messages'][1]['content']
        self.assertEqual(base64.b64decode(content[1]['video_url']['url'].split(',',1)[1]),b'compressed-video')
        self.assertEqual(base64.b64decode(content[2]['input_audio']['data']),b'compressed-audio')

    def test_response_must_preserve_ongoing_activity_and_use_current_window_timestamps(self):
        ongoing=[{'label':'working','description':'Working on a laptop.','start_time':'07:00:00'}]
        with self.assertRaisesRegex(ValueError,'omitted'):
            validate_response(ChunkActivities(on_going_activities=[],add_ended_activities=[]),ongoing,28800,28830)
        with self.assertRaisesRegex(ValueError,'outside'):
            validate_response(ChunkActivities(on_going_activities=[Ongoing(**ongoing[0])],add_ended_activities=[
                Ended(label='walking',description='Walking indoors.',start_time='09:00:00',end_time='09:00:10')]),ongoing,28800,28830)

    def test_activity_ending_after_window_is_carried_as_ongoing(self):
        result=ChunkActivities(on_going_activities=[],add_ended_activities=[
            Ended(label='getting mail',description='Getting mail.',start_time='11:54:16',end_time='11:54:30'),
            Ended(label='walking back inside',description='Walking inside.',start_time='11:54:30',end_time='11:55:00')])
        validate_response(result,[],42750,42870)
        self.assertEqual([item.label for item in result.add_ended_activities],['getting mail'])
        self.assertEqual(result.on_going_activities,[Ongoing(label='walking back inside',description='Walking inside.',start_time='11:54:30')])

    def test_activity_starting_after_window_is_dropped_for_next_window(self):
        ongoing=[{'label':'resting','description':'Resting.','start_time':'14:20:05'}]
        result=ChunkActivities(on_going_activities=[Ongoing(label='getting dressed',description='Getting dressed.',start_time='14:24:10')],
            add_ended_activities=[Ended(label='resting',description='Resting.',start_time='14:20:05',end_time='14:24:10')])
        validate_response(result,ongoing,51660,51780)
        self.assertEqual(result.add_ended_activities,[])
        self.assertEqual(result.on_going_activities,[Ongoing(label='resting',description='Resting.',start_time='14:20:05')])

    def test_overlapping_activities_are_rejected(self):
        # A new activity starting while the ongoing one continues.
        ongoing=[{'label':'working','description':'Working on a laptop.','start_time':'08:00:00'}]
        with self.assertRaisesRegex(ValueError,'overlap'):
            validate_response(ChunkActivities(on_going_activities=[Ongoing(**ongoing[0])],add_ended_activities=[
                Ended(label='using phone',description='Using a phone.',start_time='08:00:40',end_time='08:01:00')]),ongoing,28800,28920)
        # Two activities ended in the same window that overlap each other.
        with self.assertRaisesRegex(ValueError,'overlap'):
            validate_response(ChunkActivities(on_going_activities=[],add_ended_activities=[
                Ended(label='washing dishes',description='Washing dishes.',start_time='08:00:00',end_time='08:01:00'),
                Ended(label='talking with a friend',description='Talking.',start_time='08:00:30',end_time='08:01:30')]),[],28800,28920)
        # A new activity starting before the day's previous activity ended.
        with self.assertRaisesRegex(ValueError,'before the previous activity ended'):
            validate_response(ChunkActivities(on_going_activities=[Ongoing(label='cooking',description='Cooking.',start_time='08:00:00')],
                add_ended_activities=[]),[],28800,28920,not_before=28805)

    def test_back_to_back_activities_are_accepted(self):
        ongoing=[{'label':'working','description':'Working on a laptop.','start_time':'07:50:00'}]
        result=ChunkActivities(on_going_activities=[Ongoing(label='cooking',description='Cooking.',start_time='08:01:00')],add_ended_activities=[
            Ended(label='working',description='Working on a laptop.',start_time='07:50:00',end_time='08:00:20'),
            Ended(label='using phone',description='Using a phone.',start_time='08:00:20',end_time='08:01:00')])
        validate_response(result,ongoing,28800,28920,not_before=28790)
        self.assertEqual([item.label for item in result.on_going_activities],['cooking'])

    def test_only_one_activity_can_be_ongoing(self):
        with self.assertRaises(ValueError):
            ChunkActivities.model_validate({'on_going_activities':[
                {'label':'eating','description':'Eating.','start_time':'08:00:00'},
                {'label':'talking','description':'Talking.','start_time':'08:00:00'}],'add_ended_activities':[]})

    def test_runner_passes_previous_end_so_windows_do_not_overlap(self):
        groups={'DAY1':[Batch('DAY1',0,(self.source('DAY1',0,28800),)), Batch('DAY1',1,(self.source('DAY1',1,28830),))]}
        seen=[]
        class Switch:
            def infer(self, batch, ongoing, video, audio, end, not_before=None):
                seen.append(not_before)
                if batch.index==0:
                    return ChunkActivities(on_going_activities=[Ongoing(label='cooking',description='Cooking.',start_time='08:00:20')],add_ended_activities=[
                        Ended(label='working',description='Working.',start_time='08:00:00',end_time='08:00:20')]),{}
                return ChunkActivities(on_going_activities=ongoing and [Ongoing(**ongoing[0])],add_ended_activities=[]),{}
            def close(self):
                pass
        runner=self.runner(groups)
        runner.infer_factory=Switch
        with redirect_stdout(io.StringIO()):
            runner.run()
        self.assertEqual(seen,[None,28820])
        events=json.loads((self.root/'output/events/persistent_event_A1_JAKE_DAY1.json').read_text())
        self.assertEqual([(e['label'],e['start_time'],e['end_time']) for e in events],
                         [('working','08:00:00','08:00:20'),('cooking','08:00:20','08:01:00')])

    def test_retry_gives_model_its_invalid_reply_and_the_specific_duplicate(self):
        batch=Batch('DAY1',0,(self.source('DAY1',0,28800),))
        video,audio,end=self.media(batch,self.root)
        current={'label':'working','description':'Working on a laptop.','start_time':'08:00:00'}
        requests=[]
        def respond(request):
            payload=json.loads(request.content)
            requests.append(payload)
            messages=payload['messages']
            feedback=messages[-1].get('content')
            repaired=(any(message['role']=='assistant' for message in messages)
                      and isinstance(feedback,str) and 'working' in feedback and '08:00:00' in feedback)
            result={'on_going_activities':[current] if repaired else [current,current], 'add_ended_activities':[]}
            return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(result)},'finish_reason':'stop'}]})
        with httpx.Client(transport=httpx.MockTransport(respond)) as client, patch('persistent_memory.extract_egolife.time.sleep'):
            extractor=GemmaExtractor('gemma4-12b-it','http://localhost:8000/v1','EMPTY',client=client)
            result,_=extractor.infer(batch,[current],video,audio,end)
        self.assertEqual(len(requests),2)
        self.assertEqual(len(result.on_going_activities),1)

    def test_replacing_old_results_preserves_raw_videos_other_people_and_new_outputs(self):
        source=self.source('DAY1',0,28800)
        with redirect_stdout(io.StringIO()):
            self.runner({'DAY1':[Batch('DAY1',0,(source,))]}).run()
        dataset=self.root/'dataset'
        events=dataset/'persistent_events'
        events.mkdir(parents=True)
        stale=events/'persistent_event_A1_JAKE_DAY1.json'
        stale.write_text('[]')
        other=events/'persistent_event_A2_ALICE_DAY1.json'
        other.write_text('[]')
        old=self.root/'previous-results'
        old.mkdir()
        (old/'graph.db').write_text('old result')
        with redirect_stdout(io.StringIO()):
            remove_previous_results(dataset,self.root/'output',old)
        self.assertFalse(stale.exists())
        self.assertFalse(old.exists())
        self.assertTrue(other.exists())
        self.assertTrue(Path(source.path).exists())
        stale.write_text('[{"label":"new extraction"}]')
        with redirect_stdout(io.StringIO()):
            remove_previous_results(dataset,self.root/'output',old)
        self.assertIn('new extraction',stale.read_text())

    def test_old_results_cannot_be_removed_before_a_successful_raw_video_pilot(self):
        self.runner({'DAY1':[Batch('DAY1',0,(self.source('DAY1',0,28800),))]})
        old=self.root/'previous-results'
        old.mkdir()
        with self.assertRaisesRegex(ValueError,'Validate one raw-video window'):
            remove_previous_results(self.root/'dataset',self.root/'output',old)
        self.assertTrue(old.exists())



class RunLockTests(unittest.TestCase):
    def test_second_run_on_the_same_folder_is_refused_until_the_first_ends(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.lock"
            with run_lock(path):
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    with run_lock(path):
                        pass
            with run_lock(path):  # released after the first run, so a resume works
                pass

if __name__=='__main__':
    unittest.main()
