
import json

from src.ingestion import load_documents
from src.chunking import chunk_documents
from src.embeddings import get_embedding_model
from src.vector_store import create_vector_store
from src.retrieval import HybridRetriever
from src.llm import get_llm
from src.generation import RAGGenerator
from src.validation import ResponseValidator
from src.schemas import RAGResponse
from src.guardrails import EvidenceGuardrail
from src.monitoring import PerformanceMonitor

from evaluation.online_evaluation import (
    evaluate_online
)


# ==========================================
# 1. Initialize complete RAG pipeline
# ==========================================

def initialize_pipeline():

    print("\nLoading documents...")

    documents = load_documents("data")

    print("Total documents:", len(documents))


    print("\nCreating chunks...")

    chunks = chunk_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )

    print("Total chunks:", len(chunks))


    print("\nLoading embedding model...")

    embedding_model = get_embedding_model()


    print("\nCreating vector store...")

    vector_store = create_vector_store(
        chunks,
        embedding_model
    )


    print("\nInitializing hybrid retriever...")

    retriever = HybridRetriever(
        vector_store,
        chunks
    )


    print("\nInitializing LLM...")

    llm = get_llm()


    print("\nInitializing RAG generator...")

    generator = RAGGenerator(
        llm=llm,
        retriever=retriever,
        prompt_version="v2",
        context_budget=2000
    )


    print("\nInitializing response validator...")

    validator = ResponseValidator(
        llm=llm,
        max_retries=2
    )


    print("\nLoading NLI model and guardrails...")

    guardrail = EvidenceGuardrail(
        llm=llm,
        entailment_threshold=0.80,
        contradiction_threshold=0.80
    )


    return generator, validator, guardrail


# ==========================================
# 2. Process individual query
# ==========================================

def process_query(
    query,
    generator,
    validator,
    guardrail
):

    monitor = PerformanceMonitor()


    # --------------------------------------
    # Stage 1: Retrieval and generation
    # --------------------------------------

    with monitor.track(
        "retrieval_and_generation"
    ):

        result = generator.generate(query)


    monitor.add_token_usage(
        result.get("token_usage", {})
    )


    raw_answer = result["answer"]

    sources = result.get(
        "retrieved_sources", []
    )

    evidence_blocks = result.get(
        "evidence_blocks", []
    )

    tool_calls = result.get(
        "tool_calls", []
    )

    generation_status = result.get(
        "generation_status"
    )

    validation_usage = {}

    retries = 0


    # --------------------------------------
    # Stage 2: Structured output validation
    # --------------------------------------

    with monitor.track(
        "structured_validation"
    ):

        # Handle insufficient evidence
        if generation_status == "insufficient":

            validated_response = RAGResponse(
                answer=raw_answer,
                evidence_status="insufficient",
                medical_codes=[],
                citations=[],
                human_review_required=True,
                review_reason=(
                    "No sufficient retrieved evidence."
                )
            )


        # Handle generation errors
        elif generation_status == "error":

            validated_response = validator.fallback(
                "Tool execution limit reached."
            )


        # Validate and repair generated response
        else:

            (
                validated_response,
                retries,
                validation_usage
            ) = validator.validate_response(
                query=query,
                raw_answer=raw_answer,
                retrieved_sources=sources,
                tool_calls=tool_calls
            )


    monitor.add_token_usage(
        validation_usage
    )


    # Preserve response before guardrails
    pre_guardrail_status = (
        validated_response.evidence_status
    )

    pre_guardrail_response = (
        validated_response.model_dump()
    )


    # --------------------------------------
    # Stage 3: Evidence verification
    # --------------------------------------

    with monitor.track(
        "evidence_verification"
    ):

        (
            final_response,
            verification_report
        ) = guardrail.verify_response(
            query=query,
            response=validated_response,
            evidence_blocks=evidence_blocks,
            tool_calls=tool_calls
        )


    monitor.add_token_usage(
        verification_report.get(
            "token_usage", {}
        )
    )


    # --------------------------------------
    # Stage 4: Dynamic online evaluation
    # --------------------------------------

    with monitor.track(
        "online_evaluation"
    ):

        online_metrics = evaluate_online(
            response=final_response.model_dump(),
            verification_report=verification_report,
            retrieved_sources=sources,
            tool_calls=tool_calls
        )


    # --------------------------------------
    # Stage 5: Performance monitoring
    # --------------------------------------

    performance = monitor.report()

    performance["validation_retries"] = retries


    # --------------------------------------
    # Stage 6: Return complete result
    # --------------------------------------

    return {

        "query": query,

        "response": final_response.model_dump(),

        "retrieved_sources": sources,

        "tool_calls": tool_calls,

        "verification_report": verification_report,

        "pre_guardrail_status": pre_guardrail_status,

        "pre_guardrail_response": (
            pre_guardrail_response
        ),

        "online_evaluation": online_metrics,

        "performance": performance
    }


# ==========================================
# 3. Display results
# ==========================================

def display_result(result):

    print("\n" + "=" * 60)


    # Final validated answer
    print("\nFINAL VALIDATED RESPONSE:")

    print(
        json.dumps(
            result["response"],
            indent=4,
            ensure_ascii=False
        )
    )


    # Retrieved sources
    print("\nRETRIEVED SOURCES:")

    sources = result["retrieved_sources"]

    if sources:

        for source in sources:

            print("-", source)

    else:

        print("No sources retrieved.")


    # External tool calls
    print("\nTOOL CALLS:")

    if result["tool_calls"]:

        print(
            json.dumps(
                result["tool_calls"],
                indent=4,
                ensure_ascii=False
            )
        )

    else:

        print("No external tool required.")


    # Evidence verification
    print("\nEVIDENCE VERIFICATION:")

    print(
        json.dumps(
            result["verification_report"],
            indent=4,
            ensure_ascii=False
        )
    )


    # Reference-free online evaluation
    print("\nONLINE EVALUATION:")

    print(
        json.dumps(
            result["online_evaluation"],
            indent=4,
            ensure_ascii=False
        )
    )


    # Performance metrics
    print("\nPERFORMANCE METRICS:")

    print(
        json.dumps(
            result["performance"],
            indent=4
        )
    )


    print("\n" + "=" * 60)


# ==========================================
# 4. Main application
# ==========================================

def main():

    (
        generator,
        validator,
        guardrail
    ) = initialize_pipeline()


    print("\n" + "=" * 60)

    print("Healthcare RAG Assistant Ready!")

    print("Hybrid Retrieval Enabled")

    print("External Tool Calling Enabled")

    print("Structured Output Enabled")

    print("NLI Evidence Verification Enabled")

    print("LLM Evidence Auditor Enabled")

    print("Dynamic Online Evaluation Enabled")

    print("Performance Monitoring Enabled")

    print("Type 'exit' to stop.")

    print("=" * 60)


    while True:

        try:

            query = input(
                "\nEnter your question: "
            ).strip()


            if query.lower() == "exit":

                print("Application closed.")

                break


            if not query:

                continue


            result = process_query(
                query,
                generator,
                validator,
                guardrail
            )


            display_result(result)


        except KeyboardInterrupt:

            print("\nApplication stopped.")

            break


        except Exception as error:

            print("\nUnable to process query.")

            print(
                "Error type:",
                type(error).__name__
            )

            # Return a safe response instead
            # of exposing an unverified answer
            fallback = validator.fallback(
                "Pipeline execution failed."
            )

            print(
                fallback.model_dump_json(
                    indent=4
                )
            )


if __name__ == "__main__":

    main()
