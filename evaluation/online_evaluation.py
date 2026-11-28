
def evaluate_online(
    response,
    verification_report,
    retrieved_sources,
    tool_calls
):

    claims = verification_report.get(
        "claims", []
    )

    total_claims = len(claims)

    supported_claims = sum(
        claim.get("status") == "supported"
        for claim in claims
    )

    contradicted_claims = sum(
        claim.get("status") == "contradicted"
        for claim in claims
    )

    uncertain_claims = sum(
        claim.get("status") == "uncertain"
        for claim in claims
    )

    invalid_citation_claims = sum(
        claim.get("status") == "invalid_citation"
        for claim in claims
    )

    faithfulness = None
    unsupported_rate = None

    if total_claims > 0:

        faithfulness = (
            supported_claims / total_claims
        )

        unsupported_rate = (
            total_claims - supported_claims
        ) / total_claims


    # Validate citation identifiers
    allowed_sources = set(retrieved_sources)

    verified_codes = set()

    for call in tool_calls:

        result = call["result"]

        if result.get("status") == "found":

            if result.get("source"):

                allowed_sources.add(
                    result["source"]
                )

            if result.get("code"):

                verified_codes.add(
                    result["code"]
                )

    citations = response.get(
        "citations", []
    )

    citation_validity = None

    if citations:

        citation_validity = sum(
            citation in allowed_sources
            for citation in citations
        ) / len(citations)


    medical_codes = response.get(
        "medical_codes", []
    )

    code_consistency = None

    if medical_codes:

        code_consistency = sum(
            code in verified_codes
            for code in medical_codes
        ) / len(medical_codes)


    return {

        "evaluation_type": "reference_free",

        "total_claims": total_claims,

        "supported_claims": supported_claims,

        "contradicted_claims": (
            contradicted_claims
        ),

        "uncertain_claims": uncertain_claims,

        "invalid_citation_claims": (
            invalid_citation_claims
        ),

        "draft_faithfulness_proxy": faithfulness,

        "draft_unsupported_claim_rate": (
            unsupported_rate
        ),

        "final_citation_validity": (
            citation_validity
        ),

        "final_tool_code_consistency": (
            code_consistency
        ),

        "audit_verdict": verification_report.get(
            "audit_verdict"
        ),

        "guardrail_passed": verification_report.get(
            "passed", False
        ),

        "final_evidence_status": response.get(
            "evidence_status"
        )
    }
