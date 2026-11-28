
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    model_validator
)


class RAGResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    answer: str = Field(
        min_length=1,
        description="Answer with inline source citations."
    )

    evidence_status: Literal[
        "supported",
        "insufficient",
        "conflicting",
        "error"
    ]

    medical_codes: list[str] = Field(
        description="Medical codes verified by tool results."
    )

    citations: list[str] = Field(
        description="Exact source identifiers used in the answer."
    )

    human_review_required: bool

    review_reason: str


    @model_validator(mode="after")
    def validate_consistency(self):

        if self.evidence_status == "supported":

            if not self.citations:
                raise ValueError(
                    "Supported answers require citations."
                )

        if self.evidence_status in [
            "insufficient",
            "conflicting",
            "error"
        ]:

            if not self.human_review_required:
                raise ValueError(
                    "Unresolved answers require human review."
                )

            if self.medical_codes:
                raise ValueError(
                    "Unresolved answers cannot contain "
                    "definitive medical codes."
                )

        if self.medical_codes:

            if not self.human_review_required:
                raise ValueError(
                    "Medical codes require human review."
                )

        if self.human_review_required:

            if not self.review_reason.strip():
                raise ValueError(
                    "Human review requires a reason."
                )

        return self
