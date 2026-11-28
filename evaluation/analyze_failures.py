
import json

from pathlib import Path
from collections import Counter


def analyze_failure(row):

    if row.get("error"):

        return ["execution_error"]

    metrics = row.get("metrics", {})

    verification = row.get(
        "verification_report", {}
    )

    reasons = []

    recall = metrics.get("recall_at_5")

    if recall is not None and recall < 1:

        reasons.append("retrieval_failure")


    if metrics.get("tool_accuracy") == 0:

        reasons.append("tool_selection_failure")


    if metrics.get("code_accuracy") == 0:

        reasons.append("medical_code_mismatch")


    if row.get("pre_guardrail_status") == "error":

        reasons.append("generation_or_validation_error")


    if (
        row.get("pre_guardrail_status") == "supported"
        and not verification.get("passed", False)
    ):

        reasons.append("guardrail_rejection")

        if verification.get("status") == "verification_error":

            reasons.append("verification_error")

        for claim in verification.get("claims", []):

            status = claim.get("status")

            if status == "uncertain":

                reasons.append("low_nli_entailment")

            elif status == "contradicted":

                reasons.append("nli_contradiction")

            elif status == "invalid_citation":

                reasons.append("invalid_claim_citation")


    if metrics.get("correctness") == 0:

        reasons.append("answer_correctness_mismatch")


    if metrics.get("completeness") == 0:

        reasons.append("incomplete_answer")


    if metrics.get("status_accuracy") == 0:

        reasons.append("incorrect_evidence_status")


    if metrics.get("review_accuracy") == 0:

        reasons.append("human_review_mismatch")


    return sorted(set(reasons)) or ["other_failure"]


def main():

    files = list(
        Path("results").glob(
            "evaluation_v2_*.json"
        )
    )

    if not files:

        print("No V2 evaluation report found.")

        return

    latest_file = max(
        files,
        key=lambda path: path.stat().st_mtime
    )

    print("Analyzing:", latest_file)

    with open(
        latest_file,
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    counts = Counter()

    for row in report["results"]:

        if row["passed"]:

            continue

        reasons = analyze_failure(row)

        counts.update(reasons)

        print("\n" + "=" * 60)

        print("Question:", row["question"])

        print(
            "Expected:",
            row.get("expected_answer")
        )

        print(
            "Generated:",
            row.get("generated_answer")
        )

        print("Failure signals:", reasons)

        verification = row.get(
            "verification_report", {}
        )

        print(
            "Audit reason:",
            verification.get("audit_reason")
        )

        for claim in verification.get("claims", []):

            print("\nClaim:", claim.get("claim"))

            print("Status:", claim.get("status"))

            for check in claim.get("checks", []):

                print(
                    "NLI scores:",
                    check.get("result", {}).get(
                        "scores"
                    )
                )

    print("\nFAILURE SUMMARY:")

    print(
        json.dumps(
            dict(counts),
            indent=4
        )
    )


if __name__ == "__main__":

    main()
