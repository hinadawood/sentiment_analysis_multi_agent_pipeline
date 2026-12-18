"""Offline unit tests: real azure-ai-agents models and signatures, fake service client.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -t . -v
With coverage:
    .venv/bin/python -m coverage run -m unittest discover -s tests -t .
    .venv/bin/python -m coverage html        # report in htmlcov/index.html
"""

import contextlib
import inspect
import io
import os
import runpy
import unittest
from types import SimpleNamespace as NS
from unittest import mock

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import MessageRole, MessageTextContent, RunStatus, ThreadRun
from azure.core.exceptions import AzureError

import main
from src import output
from src.agents import create_agents, delete_agents, get_response_text, run_agent
from src.config import Config, create_client, load_config
from src.inputs import AGENT_SPECS, FEEDBACK
from src.pipeline import run_pipeline

ENV_NAMES = ("FOUNDRY_PROJECT_ENDPOINT", "DEPLOYMENT_NAME", "AZURE_TENANT_ID")


class FakeClient:
    """Stands in for AgentsClient; records every call, makes no network request."""

    def __init__(self, status=RunStatus.COMPLETED, reply="ok", fail_create=None,
                 fail_thread_delete=False, fail_agent_delete=(), fail_run=False):
        self.status, self.reply, self.fail_create = status, reply, fail_create
        self.fail_thread_delete, self.fail_agent_delete = fail_thread_delete, fail_agent_delete
        self.fail_run = fail_run
        self.runs, self.deleted_threads, self.deleted_agents = [], [], []
        self.messages = NS(get_last_message_text_by_role=self._last_text)
        self.threads = NS(delete=self._delete_thread)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def create_agent(self, model, name, instructions):
        if name == self.fail_create:
            raise AzureError("create failed")
        return NS(id=f"id-{name}", name=name, instructions=instructions, model=model)

    def delete_agent(self, agent_id):
        if agent_id in self.fail_agent_delete:
            raise AzureError("delete failed")
        self.deleted_agents.append(agent_id)

    def create_thread_and_process_run(self, *, agent_id, thread):
        if self.fail_run:
            raise AzureError("run call failed")
        self.runs.append((agent_id, thread))
        return NS(status=self.status, last_error="boom", thread_id=f"t{len(self.runs)}")

    def _last_text(self, thread_id, role):
        assert role == MessageRole.AGENT
        return None if self.reply is None else NS(text=NS(value=f"{self.reply}-{thread_id}"))

    def _delete_thread(self, thread_id):
        if self.fail_thread_delete:
            raise AzureError("thread delete failed")
        self.deleted_threads.append(thread_id)


def make_agents(client, model="m"):
    """Create the agents the way main() does: into a list the caller owns."""
    agents = []
    create_agents(client, model, agents)
    return agents


def an_agent(name="summarizer"):
    return NS(id=f"id-{name}", name=name, instructions="You are X.")


class QuietTestCase(unittest.TestCase):
    """Captures stdout and stderr so test runs stay readable and can be asserted on."""

    def setUp(self):
        self.out, self.err = io.StringIO(), io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(self.out))
        stack.enter_context(contextlib.redirect_stderr(self.err))
        self.addCleanup(stack.close)


class ConfigTests(unittest.TestCase):
    def env(self, **values):
        """Replace the environment and stop load_dotenv reading any real settings file."""
        patches = [mock.patch.dict(os.environ, values, clear=True),
                   mock.patch("src.config.load_dotenv")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_reads_all_settings(self):
        self.env(FOUNDRY_PROJECT_ENDPOINT="https://e/api/projects/p",
                 DEPLOYMENT_NAME="gpt", AZURE_TENANT_ID="tenant")
        self.assertEqual(load_config(), Config("https://e/api/projects/p", "gpt", "tenant"))

    def test_values_are_stripped(self):
        self.env(FOUNDRY_PROJECT_ENDPOINT="  https://e  ", DEPLOYMENT_NAME=" gpt ", AZURE_TENANT_ID=" t ")
        self.assertEqual(load_config(), Config("https://e", "gpt", "t"))

    def test_names_every_missing_variable(self):
        self.env(DEPLOYMENT_NAME="gpt")
        with self.assertRaises(ValueError) as caught:
            load_config()
        message = str(caught.exception)
        self.assertIn("FOUNDRY_PROJECT_ENDPOINT", message)
        self.assertIn("AZURE_TENANT_ID", message)
        self.assertNotIn("DEPLOYMENT_NAME", message)

    def test_blank_value_counts_as_missing(self):
        self.env(FOUNDRY_PROJECT_ENDPOINT="   ", DEPLOYMENT_NAME="gpt", AZURE_TENANT_ID="t")
        with self.assertRaisesRegex(ValueError, "FOUNDRY_PROJECT_ENDPOINT"):
            load_config()

    def test_create_client_passes_endpoint_and_tenant_credential(self):
        with mock.patch("src.config.InteractiveBrowserCredential") as credential, \
             mock.patch("src.config.AgentsClient") as client_class:
            result = create_client(Config("https://e", "gpt", "tenant"))

        credential.assert_called_once_with(tenant_id="tenant")
        client_class.assert_called_once_with(endpoint="https://e", credential=credential.return_value)
        self.assertIs(result, client_class.return_value)


class InputTests(unittest.TestCase):
    def test_pipeline_order_and_names(self):
        self.assertEqual([name for name, _ in AGENT_SPECS], ["summarizer", "classifier", "action"])

    def test_every_agent_has_instructions_and_feedback_is_not_empty(self):
        self.assertTrue(all(instructions.strip() for _, instructions in AGENT_SPECS))
        self.assertTrue(FEEDBACK.strip())


class CreateAndDeleteAgentTests(QuietTestCase):
    def test_creates_three_agents_in_order_and_prints_ids(self):
        client = FakeClient()
        agents = make_agents(client, "my-model")

        self.assertEqual([a.name for a in agents], ["summarizer", "classifier", "action"])
        self.assertTrue(all(a.model == "my-model" for a in agents))
        self.assertEqual([a.instructions for a in agents], [text for _, text in AGENT_SPECS])
        for agent in agents:
            self.assertIn(f"id: {agent.id}", self.out.getvalue())

    def test_list_keeps_agents_created_before_a_failure(self):
        client = FakeClient(fail_create="action")
        agents = []
        with self.assertRaises(AzureError):
            create_agents(client, "m", agents)
        self.assertEqual([a.name for a in agents], ["summarizer", "classifier"])

    def test_delete_agents_deletes_all_and_reports_each(self):
        client = FakeClient()
        delete_agents(client, make_agents(client))

        self.assertEqual(client.deleted_agents, ["id-summarizer", "id-classifier", "id-action"])
        self.assertIn("Deleted agent 'classifier'", self.out.getvalue())

    def test_delete_continues_after_one_failure(self):
        client = FakeClient(fail_agent_delete=("id-classifier",))
        delete_agents(client, make_agents(client))

        self.assertEqual(client.deleted_agents, ["id-summarizer", "id-action"])
        self.assertIn("could not delete agent id-classifier", self.err.getvalue())

    def test_delete_with_no_agents_does_nothing(self):
        client = FakeClient()
        delete_agents(client, [])
        self.assertEqual(client.deleted_agents, [])


class GetResponseTextTests(unittest.TestCase):
    def test_returns_stripped_text(self):
        client = FakeClient(reply="  hello  ")
        self.assertEqual(get_response_text(client, "t9"), "hello  -t9")

    def test_missing_reply_raises(self):
        with self.assertRaisesRegex(RuntimeError, "No response text found in thread t1"):
            get_response_text(FakeClient(reply=None), "t1")

    def test_blank_reply_raises(self):
        client = FakeClient()
        client.messages = NS(get_last_message_text_by_role=lambda thread_id, role: NS(text=NS(value="   ")))
        with self.assertRaises(RuntimeError):
            get_response_text(client, "t1")


class RunAgentTests(QuietTestCase):
    def test_sends_user_message_on_new_thread_to_the_right_agent(self):
        client = FakeClient()
        run_agent(client, an_agent("classifier"), "hello")

        (agent_id, thread), = client.runs
        self.assertEqual(agent_id, "id-classifier")
        (message,) = thread.messages
        self.assertEqual(message.role, MessageRole.USER)
        self.assertEqual(message.content, "hello")

    def test_success_returns_reply_and_deletes_thread(self):
        client = FakeClient()
        self.assertEqual(run_agent(client, an_agent(), "hello"), "ok-t1")
        self.assertEqual(client.deleted_threads, ["t1"])

    def test_prints_full_context_and_reply(self):
        run_agent(FakeClient(), an_agent(), "the prompt")
        printed = self.out.getvalue()
        for expected in ("summarizer", "You are X.", "the prompt", "ok-t1"):
            self.assertIn(expected, printed)

    def test_non_completed_run_raises_and_still_deletes_thread(self):
        client = FakeClient(status=RunStatus.FAILED)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            run_agent(client, an_agent(), "hello")
        self.assertEqual(client.deleted_threads, ["t1"])

    def test_missing_reply_raises_and_still_deletes_thread(self):
        client = FakeClient(reply=None)
        with self.assertRaises(RuntimeError):
            run_agent(client, an_agent(), "hello")
        self.assertEqual(client.deleted_threads, ["t1"])

    def test_blank_reply_raises(self):
        client = FakeClient(reply="")
        client.messages = NS(get_last_message_text_by_role=lambda thread_id, role: NS(text=NS(value=" ")))
        with self.assertRaises(RuntimeError):
            run_agent(client, an_agent(), "hello")

    def test_thread_delete_failure_does_not_mask_result(self):
        client = FakeClient(fail_thread_delete=True)
        self.assertEqual(run_agent(client, an_agent(), "hello"), "ok-t1")
        self.assertIn("could not delete thread t1", self.err.getvalue())

    def test_thread_delete_failure_does_not_mask_original_error(self):
        client = FakeClient(status=RunStatus.FAILED, fail_thread_delete=True)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            run_agent(client, an_agent(), "hello")

    def test_failed_service_call_propagates_and_no_thread_is_deleted(self):
        client = FakeClient(fail_run=True)
        with self.assertRaises(AzureError):
            run_agent(client, an_agent(), "hello")
        self.assertEqual(client.deleted_threads, [])


class PipelineTests(QuietTestCase):
    def test_each_output_becomes_next_input(self):
        client = FakeClient()
        run_pipeline(client, make_agents(client), "raw feedback")

        prompts = [thread.messages[0].content for _, thread in client.runs]
        self.assertEqual(prompts, ["raw feedback", "ok-t1", "ok-t2"])
        self.assertEqual([agent_id for agent_id, _ in client.runs],
                         ["id-summarizer", "id-classifier", "id-action"])

    def test_failure_stops_the_chain(self):
        client = FakeClient(status=RunStatus.FAILED)
        with self.assertRaises(RuntimeError):
            run_pipeline(client, make_agents(client), "x")
        self.assertEqual(len(client.runs), 1)

    def test_no_agents_means_no_runs(self):
        client = FakeClient()
        run_pipeline(client, [], "x")
        self.assertEqual(client.runs, [])


class OutputTests(QuietTestCase):
    def test_print_agent_created(self):
        output.print_agent_created(an_agent("classifier"))
        self.assertEqual(self.out.getvalue(), "Created agent 'classifier' (id: id-classifier)\n")

    def test_print_request_shows_name_instructions_and_prompt(self):
        output.print_request("summarizer", "brief answer", "some text")
        printed = self.out.getvalue()
        self.assertIn("Running agent: summarizer", printed)
        self.assertIn("[system] brief answer", printed)
        self.assertIn("[user]   some text", printed)

    def test_print_response(self):
        output.print_response("action", "do it")
        self.assertEqual(self.out.getvalue(), "[action] do it\n")


class MainTests(QuietTestCase):
    def run_main(self, client, inputs):
        feed = iter(inputs)

        def fake_input(_=""):
            try:
                value = next(feed)
            except StopIteration:
                raise EOFError  # what input() does when stdin closes
            if isinstance(value, BaseException):
                raise value
            return value

        with mock.patch("main.load_config", return_value=NS(deployment_name="model")), \
             mock.patch("main.create_client", return_value=client), \
             mock.patch("builtins.input", fake_input):
            return main.main()

    def test_running_the_file_as_a_script_exits_with_main_return_code(self):
        # Covers the `if __name__ == "__main__"` guard without touching Azure.
        with mock.patch("src.config.load_config", side_effect=ValueError("Missing")):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_module("main", run_name="__main__")
        self.assertEqual(caught.exception.code, 1)

    def test_bad_config_returns_1_without_creating_client(self):
        with mock.patch("main.load_config", side_effect=ValueError("Missing environment variables: X")), \
             mock.patch("main.create_client") as create:
            self.assertEqual(main.main(), 1)
        create.assert_not_called()
        self.assertIn("Configuration error", self.err.getvalue())

    def test_feedback_then_typed_input_then_exit_deletes_agents(self):
        client = FakeClient()

        self.assertEqual(self.run_main(client, ["second one", "exit"]), 0)
        self.assertEqual(len(client.runs), 6)  # 3 agents x 2 messages
        self.assertEqual(client.runs[0][1].messages[0].content, FEEDBACK)
        self.assertEqual(client.runs[3][1].messages[0].content, "second one")
        self.assertEqual(sorted(client.deleted_agents),
                         ["id-action", "id-classifier", "id-summarizer"])

    def test_exit_is_case_insensitive(self):
        client = FakeClient()
        self.assertEqual(self.run_main(client, ["  EXIT "]), 0)
        self.assertEqual(len(client.runs), 3)

    def test_empty_input_is_skipped(self):
        client = FakeClient()
        self.assertEqual(self.run_main(client, ["", "   ", "exit"]), 0)
        self.assertEqual(len(client.runs), 3)  # only the starting feedback

    def test_end_of_input_exits_cleanly_and_deletes_agents(self):
        client = FakeClient()
        self.assertEqual(self.run_main(client, []), 0)
        self.assertEqual(len(client.deleted_agents), 3)

    def test_ctrl_c_at_the_prompt_exits_cleanly(self):
        client = FakeClient()
        self.assertEqual(self.run_main(client, [KeyboardInterrupt()]), 0)
        self.assertEqual(len(client.deleted_agents), 3)

    def test_failed_message_does_not_end_chat(self):
        client = FakeClient(status=RunStatus.FAILED)
        self.assertEqual(self.run_main(client, ["again", "exit"]), 0)
        self.assertEqual(self.err.getvalue().count("Error:"), 2)
        self.assertEqual(len(client.runs), 2)  # one failing run per message

    def test_azure_error_during_a_message_does_not_end_chat(self):
        client = FakeClient(fail_run=True)
        self.assertEqual(self.run_main(client, ["exit"]), 0)
        self.assertIn("run call failed", self.err.getvalue())

    def test_agents_created_before_a_creation_failure_are_deleted(self):
        client = FakeClient(fail_create="classifier")

        self.assertEqual(self.run_main(client, []), 1)
        self.assertEqual(client.deleted_agents, ["id-summarizer"])
        self.assertIn("Azure error", self.err.getvalue())

    def test_azure_error_opening_the_client_returns_1(self):
        with mock.patch("main.load_config", return_value=NS(deployment_name="model")), \
             mock.patch("main.create_client", side_effect=AzureError("sign-in failed")):
            self.assertEqual(main.main(), 1)
        self.assertIn("sign-in failed", self.err.getvalue())

    def test_interrupt_returns_130_and_still_deletes_agents(self):
        client = FakeClient()
        with mock.patch("main.load_config", return_value=NS(deployment_name="model")), \
             mock.patch("main.create_client", return_value=client), \
             mock.patch("main.chat_loop", side_effect=KeyboardInterrupt):
            self.assertEqual(main.main(), 130)
        self.assertEqual(len(client.deleted_agents), 3)
        self.assertIn("Interrupted", self.out.getvalue())


class RealSdkSurfaceTests(unittest.TestCase):
    """Guards against SDK renames: the real classes must still offer what the code uses."""

    def setUp(self):
        self.client = AgentsClient(endpoint="https://example.invalid/api/projects/p", credential=mock.Mock())
        self.addCleanup(self.client.close)

    def test_methods_used_exist(self):
        for dotted in ("create_agent", "delete_agent", "create_thread_and_process_run",
                       "messages.get_last_message_text_by_role", "threads.delete"):
            target = self.client
            for part in dotted.split("."):
                target = getattr(target, part)
            self.assertTrue(callable(target), dotted)

    def test_run_call_accepts_keywords_used(self):
        params = inspect.signature(self.client.create_thread_and_process_run).parameters
        self.assertTrue({"agent_id", "thread"} <= set(params))

    def test_fields_read_exist(self):
        self.assertIn("last_error", ThreadRun.__annotations__)
        self.assertIn("thread_id", ThreadRun.__annotations__)
        self.assertIn("text", MessageTextContent.__annotations__)
        self.assertEqual(RunStatus.COMPLETED, "completed")


if __name__ == "__main__":
    unittest.main()
