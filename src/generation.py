
import json
import math
import time

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from src.prompts import PROMPTS
from src.tools import TOOLS, TOOL_REGISTRY


class RAGGenerator:

    def __init__(
        self,
        llm,
        retriever,
        prompt_version="v2",
        context_budget=2000
    ):

        self.llm = llm
        self.retriever = retriever
        self.context_budget = context_budget
        self.system_prompt = PROMPTS[prompt_version]

        self.llm_with_tools = llm.bind_tools(TOOLS)

        self.max_tool_rounds = 3


    # Estimate token consumption
    def estimate_tokens(self, text):

        return math.ceil(len(text) / 4)


    # Prepare retrieved context
    def build_context(self, results):

        context_blocks = []
        evidence_blocks = []
        sources = []

        used_tokens = 0

        for result in results:

            doc = result["document"]

            evidence = {
                "chunk_id": doc.metadata["chunk_id"],
                "source": doc.metadata["source"],
                "patient_id": doc.metadata.get(
                    "patient_id"
                ),
                "document_type": doc.metadata.get(
                    "document_type"
                ),
                "content": doc.page_content
            }

            block = json.dumps(
                evidence,
                ensure_ascii=False
            )

            block_tokens = self.estimate_tokens(block)

            if (
                used_tokens + block_tokens
                > self.context_budget
            ):
                continue

            context_blocks.append(block)

            evidence_blocks.append(evidence)

            sources.append(
                doc.metadata["chunk_id"]
            )

            used_tokens += block_tokens

        return (
            "\n\n".join(context_blocks),
            sources,
            evidence_blocks
        )


    # LLM generation with tool calling
    def invoke_with_tools(self, messages):

        tool_history = []

        token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }

        def record_usage(response):

            usage = response.usage_metadata or {}

            for key in token_usage:

                token_usage[key] += usage.get(
                    key, 0
                )

        for _ in range(self.max_tool_rounds):

            response = self.llm_with_tools.invoke(
                messages
            )

            record_usage(response)

            # No tool required
            if not response.tool_calls:

                return (
                    response,
                    tool_history,
                    token_usage
                )

            messages.append(response)

            # Execute requested tools
            for call in response.tool_calls:

                tool_name = call["name"]
                arguments = call["args"]

                if tool_name not in TOOL_REGISTRY:

                    result = {
                        "status": "tool_error",
                        "message": "Unknown tool."
                    }

                else:

                    try:

                        result = TOOL_REGISTRY[
                            tool_name
                        ].invoke(arguments)

                    except Exception:

                        result = {
                            "status": "tool_error",
                            "message": (
                                "Tool execution failed."
                            )
                        }

                # Record tool execution
                tool_history.append({
                    "tool": tool_name,
                    "arguments": arguments,
                    "result": result
                })

                # Return tool result to LLM
                messages.append(
                    ToolMessage(
                        content=json.dumps(result),
                        tool_call_id=call["id"]
                    )
                )

        # Stop safely when tool limit is reached
        return (
            None,
            tool_history,
            token_usage
        )


    # Handle insufficient evidence
    def empty_response(self, start_time, reason):

        return {
            "answer": reason,
            "generation_status": "insufficient",
            "retrieved_sources": [],
            "evidence_blocks": [],
            "tool_calls": [],
            "latency_seconds": round(
                time.perf_counter() - start_time, 3
            ),
            "token_usage": {}
        }


    # Complete RAG generation pipeline
    def generate(self, query):

        start_time = time.perf_counter()

        # Step 1: Hybrid retrieval
        results = self.retriever.retrieve(
            query,
            top_k=5
        )

        if not results:

            return self.empty_response(
                start_time,
                "Insufficient evidence in the "
                "provided documents."
            )

        # Step 2: Prepare context
        (
            context,
            sources,
            evidence_blocks
        ) = self.build_context(results)

        if not context:

            return self.empty_response(
                start_time,
                "Insufficient evidence within "
                "the context budget."
            )

        # Step 3: Construct LLM messages
        messages = [

            SystemMessage(
                content=self.system_prompt
            ),

            HumanMessage(
                content=(
                    f"Retrieved evidence:\n{context}"
                    f"\n\nUser question:\n{query}"
                )
            )
        ]

        # Step 4: Generate answer with tools
        (
            response,
            tool_history,
            token_usage
        ) = self.invoke_with_tools(messages)

        # Step 5: Handle tool execution limit
        if response is None:

            answer = (
                "Unable to complete the request within "
                "the tool execution limit. "
                "Human review is required."
            )

            generation_status = "error"

        else:

            answer = response.content

            generation_status = "completed"

        # Step 6: Calculate latency
        latency = time.perf_counter() - start_time

        # Step 7: Return answer and original evidence
        return {
            "answer": answer,
            "generation_status": generation_status,
            "retrieved_sources": sources,
            "evidence_blocks": evidence_blocks,
            "tool_calls": tool_history,
            "latency_seconds": round(latency, 3),
            "token_usage": token_usage
        }
