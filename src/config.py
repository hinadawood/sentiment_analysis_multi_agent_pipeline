"""Settings from .env and construction of the Agents client."""

import os
from dataclasses import dataclass

from azure.ai.agents import AgentsClient
from azure.identity import InteractiveBrowserCredential
from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    endpoint: str
    deployment_name: str
    tenant_id: str


def load_config() -> Config:
    """Read the required settings, naming any that are missing."""
    load_dotenv()
    names = ("FOUNDRY_PROJECT_ENDPOINT", "DEPLOYMENT_NAME", "AZURE_TENANT_ID")
    values = {name: os.getenv(name, "").strip() for name in names}

    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")

    return Config(
        endpoint=values["FOUNDRY_PROJECT_ENDPOINT"],
        deployment_name=values["DEPLOYMENT_NAME"],
        tenant_id=values["AZURE_TENANT_ID"],
    )


def create_client(config: Config) -> AgentsClient:
    """Create the client. The browser sign-in opens on the first service call."""
    return AgentsClient(endpoint=config.endpoint, credential=InteractiveBrowserCredential(tenant_id=config.tenant_id))
