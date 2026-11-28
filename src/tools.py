
import json
from pathlib import Path

from langchain_core.tools import tool


DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "icd10_codes.json"
)


def normalize(text):
    return " ".join(text.lower().strip().split())


@tool
def lookup_icd10(diagnosis: str) -> dict:
    """
    Look up an ICD-10-CM code for an explicitly
    documented and confirmed diagnosis.

    Do not use for suspected, negated, historical-only
    or conflicting diagnoses.
    """

    try:
        with open(DATA_PATH, encoding="utf-8") as file:
            records = json.load(file)

        for record in records:

            if normalize(record["diagnosis"]) == normalize(diagnosis):

                return {
                    "status": "found",
                    "diagnosis": record["diagnosis"],
                    "code": record["code"],
                    "source": "icd10_codes.json",
                    "catalogue_type": "mock",
                    "human_review_required": True
                }

        return {
            "status": "not_found",
            "diagnosis": diagnosis,
            "code": None,
            "human_review_required": True
        }

    except (OSError, ValueError, KeyError):

        return {
            "status": "tool_error",
            "code": None,
            "human_review_required": True
        }


TOOLS = [
    lookup_icd10
]


TOOL_REGISTRY = {
    tool.name: tool
    for tool in TOOLS
}
