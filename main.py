"""Entry point: set up the agents, chat until 'exit', then clean up."""

import sys

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import Agent
from azure.core.exceptions import AzureError

from src.agents import create_agents, delete_agents
from src.config import create_client, load_config
from src.inputs import FEEDBACK
from src.pipeline import run_pipeline


def chat_loop(client: AgentsClient, agents: list[Agent]) -> None:
    """Process FEEDBACK first, then whatever is typed, until 'exit'."""
    feedback = FEEDBACK
    while True:
        if feedback:
            try:
                run_pipeline(client, agents, feedback)
            except (RuntimeError, AzureError) as error:
                # One failed message should not end the chat.
                print(f"Error: {error}", file=sys.stderr)

        try:
            feedback = input("\nFeedback (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if feedback.lower() == "exit":
            return


def main() -> int:
    try:
        config = load_config()
    except ValueError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 1

    try:
        with create_client(config) as client:
            agents: list[Agent] = []
            try:
                create_agents(client, config.deployment_name, agents)
                chat_loop(client, agents)
            finally:
                delete_agents(client, agents)
    except AzureError as error:
        print(f"Azure error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
