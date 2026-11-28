
import csv
import json
from pathlib import Path
from datetime import datetime

from main import (
    initialize_pipeline,
    process_query
)

from src.llm import get_llm
from src.prompts import PROMPTS

from evaluation.judge import AnswerJudge

from evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    status_accuracy,
    tool_accuracy,
    code_accuracy,
    review_accuracy,
    citation_recall,
    mean
)


ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    ROOT / "evaluation" / "dataset.json"
)

RESULTS_DIR = ROOT / "results"


def load_dataset():

    with open(
        DATASET_PATH,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def evaluate_case(
    case,
    generator,
    validator,
    guardrail,
    judge
):

    result = process_query(
        case["question"],
        generator,
        validator,
        guardrail
    )

    response = result["response"]

    retrieved = result["retrieved_sources"]

    relevant = case["relevant_sources"]

    tool_calls = result["tool_calls"]

    verification = result["verification_report"]

    performance = result["performance"]

    # Reference-based semantic evaluation
    judgment = judge.evaluate(
        question=case["question"],
        expected_answer=case["expected_answer"],
        generated_answer=response["answer"]
    )

    # Reference-free guardrail signal
    # None means the semantic audit was skipped.
    faithfulness_proxy = None

    if result["pre_guardrail_status"] == "supported":

        faithfulness_proxy = int(
            verification.get("passed", False)
        )

    metrics = {

        "recall_at_5": recall_at_k(
            retrieved, relevant, 5
        ),

        "precision_at_5": precision_at_k(
            retrieved, relevant, 5
        ),

        "reciprocal_rank": reciprocal_rank(
            retrieved, relevant
        ),

        "correctness": judgment["correctness"],

        "completeness": judgment["completeness"],

        "relevance": judgment["relevance"],

        "faithfulness_proxy": faithfulness_proxy,

        "citation_recall": citation_recall(
            response["citations"],
            relevant
        ),

        "status_accuracy": status_accuracy(
            response["evidence_status"],
            case["expected_status"]
        ),

        "tool_accuracy": tool_accuracy(
            tool_calls,
            case["expected_tools"]
        ),

        "code_accuracy": code_accuracy(
            response["medical_codes"],
            case["expected_codes"]
        ),

        "review_accuracy": review_accuracy(
            response["human_review_required"],
            case["expected_review"]
        )
    }

    # Verify successful tool execution
    tool_success = all(
        call["result"].get("status") == "found"
        for call in tool_calls
    )

    # A strict end-to-end pass condition
    passed = all([
        metrics["correctness"] == 1,
        metrics["completeness"] == 1,
        metrics["relevance"] == 1,
        metrics["status_accuracy"] == 1,
        metrics["tool_accuracy"] == 1,
        metrics["code_accuracy"] == 1,
        metrics["review_accuracy"] == 1,
        tool_success,
        metrics["citation_recall"] in (1.0, None),
        response["evidence_status"] != "error",
        (
            response["evidence_status"] != "supported"
            or verification.get("passed", False)
        )
    ])

    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_answer": case["expected_answer"],
        "generated_answer": response["answer"],
        "expected_status": case["expected_status"],
        "actual_status": response["evidence_status"],
        "pre_guardrail_status": (
            result["pre_guardrail_status"]
        ),
        "passed": passed,
        "metrics": metrics,
        "judge_explanation": judgment["explanation"],
        "judge_token_usage": judgment["token_usage"],
        "retrieved_sources": retrieved,
        "citations": response["citations"],
        "tool_calls": tool_calls,
        "verification_report": verification,
        "performance": performance
    }


def summarize(results):

    if not results:
        return {}

    completed = [
        row for row in results
        if "metrics" in row
    ]

    passed = sum(
        int(row["passed"])
        for row in results
    )

    summary = {
        "total_questions": len(results),
        "completed_questions": len(completed),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results),
        "execution_errors": (
            len(results) - len(completed)
        )
    }

    if not completed:
        return summary

    metric_names = completed[0]["metrics"].keys()

    for name in metric_names:

        summary[name] = mean([
            row["metrics"][name]
            for row in completed
        ])

    summary["mrr"] = summary.pop(
        "reciprocal_rank"
    )

    summary["average_latency_seconds"] = mean([
        row["performance"]["latency_seconds"]
        for row in completed
    ])

    summary["average_input_tokens"] = mean([
        row["performance"]["token_usage"].get(
            "input_tokens", 0
        )
        for row in completed
    ])

    summary["average_output_tokens"] = mean([
        row["performance"]["token_usage"].get(
            "output_tokens", 0
        )
        for row in completed
    ])

    summary["average_total_tokens"] = mean([
        row["performance"]["token_usage"].get(
            "total_tokens", 0
        )
        for row in completed
    ])

    # Evaluate expected refusals separately
    refusal_cases = [
        row for row in results
        if row.get("expected_status")
        == "insufficient"
    ]

    summary["refusal_accuracy"] = mean([
        int(
            row.get("actual_status")
            == "insufficient"
        )
        for row in refusal_cases
    ])

    return summary


def save_results(results, summary, version):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    json_path = RESULTS_DIR / (
        f"evaluation_{version}_{timestamp}.json"
    )

    csv_path = RESULTS_DIR / (
        f"evaluation_{version}_{timestamp}.csv"
    )

    report = {
        "prompt_version": version,
        "summary": summary,
        "results": results
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    rows = []

    for result in results:

        rows.append({
            "id": result["id"],
            "category": result["category"],
            "question": result["question"],
            "passed": result["passed"],
            "expected_status": result.get(
                "expected_status"
            ),
            "actual_status": result.get(
                "actual_status"
            ),
            **result.get("metrics", {}),
            "latency_seconds": result.get(
                "performance", {}
            ).get("latency_seconds"),
            "total_tokens": result.get(
                "performance", {}
            ).get("token_usage", {}).get(
                "total_tokens"
            ),
            "error": result.get("error", "")
        })

    fieldnames = sorted({
        key
        for row in rows
        for key in row
    })

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nJSON report:", json_path)
    print("CSV report:", csv_path)


def run_evaluation(
    dataset,
    generator,
    validator,
    guardrail,
    judge,
    version
):

    generator.system_prompt = PROMPTS[version]

    results = []

    print(f"\nEvaluating prompt {version}")

    for case in dataset:

        print("\n" + "-" * 60)

        print(case["id"], case["question"])

        try:

            result = evaluate_case(
                case,
                generator,
                validator,
                guardrail,
                judge
            )

            results.append(result)

            print(
                "Result:",
                "PASS" if result["passed"]
                else "FAIL"
            )

            print(
                "Answer:",
                result["generated_answer"]
            )

        except Exception as error:

            results.append({
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_status": (
                    case["expected_status"]
                ),
                "passed": False,
                "error": type(error).__name__
            })

            print(
                "Evaluation error:",
                type(error).__name__
            )

    summary = summarize(results)

    save_results(
        results,
        summary,
        version
    )

    return summary


def main():

    dataset = load_dataset()

    generator, validator, guardrail = (
        initialize_pipeline()
    )

    judge = AnswerJudge(
        get_llm()
    )

    summaries = {}

    for version in ["v1", "v2"]:

        summaries[version] = run_evaluation(
            dataset,
            generator,
            validator,
            guardrail,
            judge,
            version
        )

    print("\n" + "=" * 60)

    print("FINAL EVALUATION SUMMARY")

    print(
        json.dumps(
            summaries,
            indent=4
        )
    )


if __name__ == "__main__":

    main()
