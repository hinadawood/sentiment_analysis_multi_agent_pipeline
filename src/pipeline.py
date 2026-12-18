"""Sequential hand-off between agents."""

from azure.ai.agents import AgentsClient
from azure.ai.agents.models import Agent

from .agents import run_agent


def run_pipeline(client: AgentsClient, agents: list[Agent], feedback: str) -> None:
    """Run the agents in list order, feeding each output into the next."""
    text = feedback
    for agent in agents:
        text = run_agent(client, agent, text)
