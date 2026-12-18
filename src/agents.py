"""Create, run, parse and delete agents."""

import sys
from src.inputs import AGENT_SPECS

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import (
    Agent,
    AgentThreadCreationOptions,
    MessageRole,
    RunStatus,
    ThreadMessageOptions,
)
from azure.core.exceptions import AzureError

from .output import print_agent_created, print_request, print_response


def create_agents(client: AgentsClient, model: str, agents: list[Agent]) -> None:
    """Create one agent per spec, appending each to `agents` as it is made.

    The caller owns the list, so it can delete whatever exists in a `finally`
    block even when a later creation fails.
    """
    for name, instructions in AGENT_SPECS:
        agent = client.create_agent(model=model, name=name, instructions=instructions)
        agents.append(agent)
        print_agent_created(agent)


def get_response_text(client: AgentsClient, thread_id: str) -> str:
    """Return the text of the agent's latest reply in the thread."""
    message = client.messages.get_last_message_text_by_role(
        thread_id=thread_id, role=MessageRole.AGENT
    )
    text = message.text.value.strip() if message else ""
    if not text:
        raise RuntimeError(f"No response text found in thread {thread_id}")
    return text


def run_agent(client: AgentsClient, agent: Agent, prompt: str) -> str:
    """Run one agent on a new thread and return its reply."""
    print_request(agent.name, agent.instructions, prompt)

    # One call creates the thread, adds the message, runs and polls to the end.
    run = client.create_thread_and_process_run(
        agent_id=agent.id,
        thread=AgentThreadCreationOptions(
            messages=[ThreadMessageOptions(role=MessageRole.USER, content=prompt)]
        ),
    )
    try:
        if run.status != RunStatus.COMPLETED:
            raise RuntimeError(
                f"Agent '{agent.name}' run ended as '{run.status}': {run.last_error}"
            )
        text = get_response_text(client, run.thread_id)
        print_response(agent.name, text)
        return text
    finally:
        _delete_thread(client, run.thread_id)


def _delete_thread(client: AgentsClient, thread_id: str) -> None:
    """Delete a thread without hiding an error already being raised."""
    try:
        client.threads.delete(thread_id)
    except AzureError as error:
        print(f"Warning: could not delete thread {thread_id}: {error}", file=sys.stderr)


def delete_agents(client: AgentsClient, agents: list[Agent]) -> None:
    """Delete every agent, continuing if one deletion fails."""
    for agent in agents:
        try:
            client.delete_agent(agent.id)
            print(f"Deleted agent '{agent.name}' (id: {agent.id})")
        except AzureError as error:
            print(
                f"Warning: could not delete agent {agent.id}: {error}", file=sys.stderr
            )
