"""All console formatting."""

from azure.ai.agents.models import Agent

RULE = "-" * 72


def print_agent_created(agent: Agent) -> None:
    print(f"Created agent '{agent.name}' (id: {agent.id})")


def print_request(name: str, instructions: str, prompt: str) -> None:
    """Show the full context sent to the model."""
    print(f"\n{RULE}\nRunning agent: {name}\n{RULE}")
    print(f"[system] {instructions}")
    print(f"[user]   {prompt}")


def print_response(name: str, text: str) -> None:
    print(f"[{name}] {text}")
