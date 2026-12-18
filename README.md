# Sentiment analysis multi-agent pipeline

Three Azure AI agents process customer feedback in order: a summarizer, a classifier (Positive, Negative or Feature Request) and an action agent. Each agent's output becomes the next agent's input. The script then chats until you type `exit`, and deletes the agents when it ends.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

Then fill in the three values in `.env`: `FOUNDRY_PROJECT_ENDPOINT`, `DEPLOYMENT_NAME` and `AZURE_TENANT_ID`.

To run the app only, install `requirements.txt` instead of `requirements-dev.txt`.

## Run the project

```bash
.venv/bin/python main.py
```

A browser window opens for Azure sign-in. The script creates the agents, processes the sample feedback in `src/inputs.py`, then asks for more feedback. Type `exit` to finish. A real run creates and deletes agents in your Foundry project.

## Run the tests

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```

The tests are offline. They use a fake client, so they need no Azure account or network.

## Run coverage

```bash
.venv/bin/python -m coverage run -m unittest discover -s tests -t .
```

```bash
.venv/bin/python -m coverage report
```

```bash
.venv/bin/python -m coverage html
```

Open `htmlcov/index.html` in a browser to see the HTML report. Settings are in `.coveragerc`.

## Project layout

| Path | Purpose |
|---|---|
| `main.py` | Entry point and chat loop |
| `src/config.py` | Settings and client creation |
| `src/inputs.py` | Agent instructions, sample feedback, agent order |
| `src/agents.py` | Create, run and delete agents |
| `src/pipeline.py` | Passes each output to the next agent |
| `src/output.py` | Console output |
| `tests/` | Offline unit tests |
| `plans/`, `prompts/` | Saved plan and prompt (PDF and Markdown) |
