"""Script inputs. Edit these without touching the logic."""

SUMMARIZER_INSTRUCTIONS = """
You are a feedback summarizer.
Given a piece of raw customer feedback, produce a single concise, neutral sentence
that captures the core point. No opinions, no formatting — just the summary sentence.
""".strip()

CLASSIFIER_INSTRUCTIONS = """
You are a feedback classifier.
Given a summary of customer feedback, respond with exactly one of:
  Positive
  Negative
  Feature Request
No explanation — just the label.
""".strip()

ACTION_INSTRUCTIONS = """
You are a customer success agent.
Given a feedback classification, recommend a single concrete follow-up action
in one sentence. Be specific and actionable.
""".strip()

# ============================================================
# Customer feedback to process
# ============================================================

FEEDBACK = """
I use the dashboard every day to monitor metrics, and it works well overall.
But when I'm working late at night, the bright screen is really harsh on my eyes.
If you added a dark mode option, it would make the experience much more comfortable.
"""

# (name, instructions) in the order the pipeline runs them.
AGENT_SPECS = (
    ("summarizer", SUMMARIZER_INSTRUCTIONS),
    ("classifier", CLASSIFIER_INSTRUCTIONS),
    ("action", ACTION_INSTRUCTIONS),
)
