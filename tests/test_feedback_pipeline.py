"""The five tests that matter most. Offline: real SDK models, fake service client.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -t . -v
"""

import contextlib
import inspect
import io
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import MessageRole, MessageTextContent, RunStatus, ThreadRun
from azure.core.exceptions import AzureError

import main
from src.agents import create_agents, run_agent
from src.pipeline import run_pipeline


class FakeClient:
    """Stands in for AgentsClient; records every call, makes no network request."""

    def __init__(self, status=RunStatus.COMPLETED, reply="ok", fail_create=None):
        self.status, self.reply, self.fail_create = status, reply, fail_create
        self.runs, self.deleted_threads, self.deleted_agents = [], [], []
        self.messages = NS(get_last_message_text_by_role=self._last_text)
        self.threads = NS(delete=self.deleted_threads.append)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def create_agent(self, model, name, instructions):
        if name == self.fail_create:
            raise AzureError("create failed")
        return NS(id=f"id-{name}", name=name, instructions=instructions)

    def delete_agent(self, agent_id):
        self.deleted_agents.append(agent_id)

    def create_thread_and_process_run(self, *, agent_id, thread):
        self.runs.append((agent_id, thread))
        return NS(status=self.status, last_error="boom", thread_id=f"t{len(self.runs)}")

    def _last_text(self, thread_id, role):
        assert role == MessageRole.AGENT
        return None if self.reply is None else NS(text=NS(value=f"{self.reply}-{thread_id}"))


def make_agents(client):
    """Create the agents the way main() does: into a list the caller owns."""
    agents = []
    create_agents(client, "model", agents)
    return agents


class FeedbackPipelineTests(unittest.TestCase):
    def setUp(self):
        # Keep test output readable: swallow the script's prints.
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        self.addCleanup(stack.close)

    def run_main(self, client, inputs):
        feed = iter(inputs)

        def fake_input(_=""):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError  # what input() does when stdin closes

        with mock.patch("main.load_config", return_value=NS(deployment_name="model")), \
             mock.patch("main.create_client", return_value=client), \
             mock.patch("builtins.input", fake_input):
            return main.main()

    def test_each_output_becomes_the_next_agents_input(self):
        client = FakeClient()
        run_pipeline(client, make_agents(client), "raw feedback")

        prompts = [thread.messages[0].content for _, thread in client.runs]
        self.assertEqual(prompts, ["raw feedback", "ok-t1", "ok-t2"])
        self.assertEqual([agent_id for agent_id, _ in client.runs],
                         ["id-summarizer", "id-classifier", "id-action"])
        self.assertTrue(all(t.messages[0].role == MessageRole.USER for _, t in client.runs))

    def test_failed_run_or_missing_reply_raises_and_thread_is_deleted(self):
        agent = NS(id="a1", name="summarizer", instructions="You are X.")
        cases = {
            "run not completed": FakeClient(status=RunStatus.FAILED),
            "no reply in thread": FakeClient(reply=None),
        }
        for label, client in cases.items():
            with self.subTest(label), self.assertRaises(RuntimeError):
                run_agent(client, agent, "hello")
            self.assertEqual(client.deleted_threads, ["t1"], label)

    def test_agents_created_before_a_creation_failure_are_deleted(self):
        client = FakeClient(fail_create="classifier")

        self.assertEqual(self.run_main(client, []), 1)
        self.assertEqual(client.deleted_agents, ["id-summarizer"])

    def test_chat_processes_feedback_then_typed_input_and_deletes_agents(self):
        client = FakeClient()

        self.assertEqual(self.run_main(client, ["second one", "exit"]), 0)
        self.assertEqual(len(client.runs), 6)  # 3 agents x 2 messages
        self.assertEqual(client.runs[3][1].messages[0].content, "second one")
        self.assertEqual(sorted(client.deleted_agents),
                         ["id-action", "id-classifier", "id-summarizer"])

    def test_sdk_calls_and_fields_the_code_relies_on_exist(self):
        client = AgentsClient(endpoint="https://example.invalid/api/projects/p", credential=mock.Mock())
        self.addCleanup(client.close)

        for dotted in ("create_agent", "delete_agent", "create_thread_and_process_run",
                       "messages.get_last_message_text_by_role", "threads.delete"):
            target = client
            for part in dotted.split("."):
                target = getattr(target, part)
            self.assertTrue(callable(target), dotted)

        params = inspect.signature(client.create_thread_and_process_run).parameters
        self.assertTrue({"agent_id", "thread"} <= set(params))
        self.assertIn("last_error", ThreadRun.__annotations__)
        self.assertIn("thread_id", ThreadRun.__annotations__)
        self.assertIn("text", MessageTextContent.__annotations__)
        self.assertEqual(RunStatus.COMPLETED, "completed")


if __name__ == "__main__":
    unittest.main()
