"""Replay the failing production threads on the current agent (Lesson 3.6).

The agent answers only each thread's last request. The budget judge is attached
to the dataset in LangSmith, so it grades the runs without being passed here.

    python -m evals.run_budget_regression
"""

import os
import tempfile

from dotenv import load_dotenv
from langsmith import evaluate

load_dotenv()

from travel_assistant import config  # noqa: E402
from travel_assistant.agent import agent  # noqa: E402
from travel_assistant.db import reset_db  # noqa: E402
from travel_assistant.tools import Context  # noqa: E402

DATASET_NAME = "failed_within_budget_alligned"


def run_agent(inputs: dict) -> dict:
    reset_db()  # every thread starts from a clean database
    # user_001 has seeded bookings that could clash with a thread's hotel dates.
    return agent.invoke({"messages": inputs["messages"]}, context=Context(user_id="eval_user"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        config.DB_PATH = os.path.join(folder, "eval.db")  # leave travel.db alone
        evaluate(
            run_agent,
            data=DATASET_NAME,
            experiment_prefix="no-trimming",
            max_concurrency=1,  # the threads share one database path
        )
