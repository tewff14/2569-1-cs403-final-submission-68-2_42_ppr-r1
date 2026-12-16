import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from routine_graph.agent.query_agent import QueryAgent
from routine_graph.agent.summarize_agent import SummarizeAgent, Summary
from routine_graph.cli import main
from routine_graph.database.sqlite_controller import Database
from routine_graph.retrieval import Retriever
from routine_graph.utils.embedding import ActivityEmbedder

BASE_URL = 'https://embeddings.example/v1'
import test_pipeline
from test_pipeline import FixtureEmbedder, FixtureSummarizer


class ScriptedChat(BaseChatModel):
    responses: list[AIMessage]
    _cursor: int = PrivateAttr(default=0)

    @property
    def _llm_type(self):
        return 'scripted-test-chat'

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        response = self.responses[min(self._cursor, len(self.responses) - 1)]
        self._cursor += 1
        #Each simulated model turn needs a fresh message identity, like a live model.
        return ChatResult(generations=[ChatGeneration(message=response.model_copy(deep=True, update={"id": None}))])


def call_tool(name, args, id_):
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': id_, 'type': 'tool_call'}])


class RetrievalTests(unittest.TestCase):
    setUp = test_pipeline.PipelineTests.setUp
    write_day = test_pipeline.PipelineTests.write_day
    def test_three_channels_and_evidence_traversal(self):
        self.pipeline.run([self.write_day('DAY1'), self.write_day('DAY2')])
        retriever = Retriever(self.pipeline.db, self.pipeline.index_path, self.embedder)
        for channel in ('activity', 'habit', 'routine'):
            hits = retriever.search(channel, 'coffee', participant='A1_JAKE', limit=1)
            self.assertEqual(len(hits), 1)
            detail = retriever.inspect(channel, hits[0]['id'], participant='A1_JAKE', limit=1)
            self.assertIn('node', detail)
            self.assertNotIn('event_ids', detail['node'])
        detail = retriever.inspect('routine', 0, limit=1)
        self.assertTrue(detail['has_more'])
        remainder = retriever.inspect('routine', 0, limit=50, offset=detail['next_offset'])
        self.assertEqual(len(remainder['activities']), 3)
        self.assertEqual(retriever.follow(1)[0]['label'], 'washing dishes')
        self.assertEqual(retriever.follow(2, direction='before')[0]['label'], 'drinking coffee')
        self.assertEqual(retriever.follow(2), [])  #never crosses to the next day
        self.assertEqual(retriever.search('activity', 'coffee', participant='missing'), [])
        self.assertIn('error', retriever.inspect('habit', 0, participant='missing'))

    def test_real_agent_tool_loop_returns_observed_sources(self):
        self.pipeline.run([self.write_day('DAY1'), self.write_day('DAY2')])
        retriever = Retriever(self.pipeline.db, self.pipeline.index_path, self.embedder)
        chat = ScriptedChat(responses=[
            call_tool('search_routines', {'query': 'coffee dishes'}, 'search'),
            call_tool('inspect_node', {'channel': 'routine', 'node_id': 0}, 'inspect'),
            call_tool('follow_activities', {'event_id': 1}, 'follow'),
            AIMessage(content='You usually wash dishes after coffee. [routine:0] [activity:2]')])
        answer = QueryAgent(retriever, chat_model=chat).ask('What do I do after drinking coffee?')
        self.assertIn('wash dishes', answer['answer'])
        references = {item['reference'] for item in answer['evidence']}
        self.assertIn('routine:0', references)
        self.assertIn('activity:2', references)
        self.assertEqual(chat._cursor, 4)

    def test_agent_requires_person_and_stops_unbounded_search(self):
        self.pipeline.run([self.write_day('DAY1'), self.write_day('DAY2')])
        retriever = Retriever(self.pipeline.db, self.pipeline.index_path, self.embedder)
        chat = ScriptedChat(responses=[call_tool('search_habits', {'query': 'coffee'}, 'again')])
        answer = QueryAgent(retriever, chat_model=chat, max_steps=3).ask('Tell me my habits')
        self.assertTrue(answer['limit_reached'])
        self.pipeline.run([self.write_day('DAY1', participant='A2_ALICE')])
        with self.assertRaisesRegex(ValueError, 'participant'):
            QueryAgent(retriever, chat_model=chat).ask('Tell me my habits')

    def test_search_filters_before_taking_top_k_and_rejects_model_mismatch(self):
        self.pipeline.run([self.write_day(day, participant=person) for person in ('A1_JAKE', 'A2_ALICE') for day in ('DAY1', 'DAY2')])
        retriever = Retriever(self.pipeline.db, self.pipeline.index_path, self.embedder)
        for hit in retriever.search('activity', 'coffee', participant='A2_ALICE', day='DAY2', limit=1):
            self.assertEqual(hit['node']['participant'], 'A2_ALICE')
            self.assertEqual(hit['node']['day'], 'DAY2')
        incompatible = FixtureEmbedder()
        incompatible.fingerprint = 'other-model'
        with self.assertRaisesRegex(ValueError, 'differs'):
            Retriever(self.pipeline.db, self.pipeline.index_path, incompatible).search('habit', 'coffee')

    def test_cli_ingest_search_traverse_and_ask(self):
        paths = [self.write_day('DAY1'), self.write_day('DAY2')]
        common = ['--db', str(self.root / 'cli.db'), '--index', str(self.root / 'cli.faiss')]
        from routine_graph.ingestion.ingest import IngestionPipeline
        with patch('routine_graph.cli.IngestionPipeline', side_effect=lambda **kwargs: IngestionPipeline(
                **kwargs, embedder=FixtureEmbedder(), summarize_agent=FixtureSummarizer())), contextlib.redirect_stdout(io.StringIO()) as output:
            main(['ingest', *paths, *common, '--habit-min-samples', '2', '--routine-min-samples', '2', '--habit-eps', '.1', '--routine-eps', '.1'])
        self.assertEqual(json.loads(output.getvalue())['routines'], 1)
        with patch('routine_graph.retrieval.ActivityEmbedder', return_value=self.embedder), contextlib.redirect_stdout(io.StringIO()) as output:
            main(['search', 'coffee', '--channel', 'habit', *common])
        self.assertEqual(json.loads(output.getvalue())['habit'][0]['node']['label'], 'drinking coffee')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(['show', 'routine', '0', *common])
        self.assertEqual(len(json.loads(output.getvalue())['activities']), 4)
        chat = ScriptedChat(responses=[call_tool('search_habits', {'query': 'coffee'}, 'first'),
                                       AIMessage(content='You drink coffee. [habit:0]')])
        with patch('routine_graph.retrieval.ActivityEmbedder', return_value=self.embedder), patch('routine_graph.agent.query_agent.init_chat_model', return_value=chat), contextlib.redirect_stdout(io.StringIO()) as output:
            main(['ask', 'What do I drink?', *common])
        self.assertIn('coffee', json.loads(output.getvalue())['answer'])


class HostedEmbeddingTests(unittest.TestCase):
    def test_hosted_requests_use_plain_text_correct_model_and_query_instructions(self):
        requests = []
        def respond(request):
            payload = json.loads(request.content)
            requests.append((request, payload))
            return httpx.Response(200, json={'data': [
                {'index': index, 'embedding': [index + 1, 1, 0]} for index in reversed(range(len(payload['input'])))]})
        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            embedder = ActivityEmbedder(api_key='fixture-key', base_url=BASE_URL, dimensions=3, batch_size=2, client=client)
            vectors = embedder.embed_texts(['coffee', 'dishes', 'working'])
            self.assertEqual(len(vectors), 3)
            self.assertEqual(len(requests), 2)
            self.assertEqual(str(requests[0][0].url), BASE_URL + '/embeddings')
            self.assertEqual(requests[0][0].headers['Authorization'], 'Bearer fixture-key')
            self.assertEqual(requests[0][1]['input'], ['coffee', 'dishes'])
            self.assertEqual(requests[0][1]['model'], 'qwen3-embedding-8b')
            self.assertGreater(vectors[1][0], vectors[0][0])
            embedder.embed_query('What follows coffee?')
            self.assertIn('Instruct:', requests[-1][1]['input'][0])
            self.assertIn('Query: What follows coffee?', requests[-1][1]['input'][0])
            self.assertNotIn('fixture-key', json.dumps(embedder.configuration))

    def test_missing_key_fails_before_request(self):
        with patch.dict('os.environ', {}, clear=True):
            with httpx.Client(transport=httpx.MockTransport(lambda request: self.fail('unexpected request'))) as client:
                with self.assertRaisesRegex(ValueError, 'EMBEDDING_API_KEY'):
                    ActivityEmbedder(client=client).embed('coffee', 'drinking coffee')

    def test_invalid_embedding_response_is_rejected(self):
        for data in ([{'index': 1, 'embedding': [1, 0]}], [{'index': 0, 'embedding': [0, 0]}]):
            with self.subTest(data=data), httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'data': data}))) as client:
                with self.assertRaises(ValueError):
                    ActivityEmbedder(api_key='fixture', base_url=BASE_URL, client=client).embed_texts(['coffee'])


class StorageAndSummaryTests(unittest.TestCase):
    def test_original_database_schema_migrates_without_losing_event_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'old.db')
            connection = sqlite3.connect(path)
            connection.execute('CREATE TABLE events (event_id INTEGER PRIMARY KEY, participant TEXT NOT NULL, day TEXT NOT NULL, event_index INTEGER NOT NULL, label TEXT NOT NULL, description TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, cluster_id INTEGER, UNIQUE(participant,day,event_index))')
            connection.execute("INSERT INTO events VALUES (42,'Jake','DAY1',0,'coffee','drink','08:00:00','08:10:00',NULL)")
            connection.commit()
            connection.close()
            db = Database(path)
            try:
                self.assertEqual(db.get_events()[0][0], 42)
                self.assertEqual(db.records('activity')[0]['metadata'], {})
            finally:
                db.close()

    def test_summary_context_is_bounded(self):
        class RecordingStructured:
            messages = None
            def invoke(self, messages):
                self.messages = messages
                return Summary(label='coffee', description='Drinking coffee')
        structured = RecordingStructured()
        class Chat:
            def with_structured_output(self, schema):
                return structured
        summarizer = SummarizeAgent(chat_model=Chat(), max_context_chars=1000)
        events = [{'label': 'coffee', 'description': 'x' * 10000, 'start_time': '08:00:00', 'end_time': '08:10:00', 'day': 'DAY1'}] * 100
        summarizer.summarize_events(events)
        self.assertLessEqual(len(structured.messages[1].content), 1008)
        summarizer.summarize_sequences([events] * 100)
        self.assertLessEqual(len(structured.messages[1].content), 1012)


if __name__ == '__main__':
    unittest.main()
