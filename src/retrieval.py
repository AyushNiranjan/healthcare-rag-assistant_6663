
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


def tokenize(text):
    return re.findall(
        r"\b\w+(?:[.-]\w+)*\b",
        text.lower()
    )


class HybridRetriever:

    def __init__(self, vector_store, chunks):

        self.vector_store = vector_store
        self.chunks = chunks

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device="cpu"
        )

    def extract_patient_ids(self, query):

        return set(
            re.findall(r"\bP\d+\b", query.upper())
        )

    def eligible(self, doc, patient_id):

        doc_type = doc.metadata.get("document_type")

        if doc_type == "policy":
            return True

        if patient_id is None:
            return False

        return (
            doc_type == "clinical_note"
            and doc.metadata.get("patient_id") == patient_id
        )

    def semantic_search(self, query, patient_id, k=10):

        results = self.vector_store.similarity_search(
            query,
            k=k,
            filter=lambda metadata: self.eligible_metadata(
                metadata, patient_id
            ),
            fetch_k=self.vector_store.index.ntotal
        )

        return results

    def eligible_metadata(self, metadata, patient_id):

        if metadata.get("document_type") == "policy":
            return True

        return (
            patient_id is not None
            and metadata.get("document_type") == "clinical_note"
            and metadata.get("patient_id") == patient_id
        )

    def keyword_search(self, query, patient_id, k=10):

        eligible_chunks = [
            doc for doc in self.chunks
            if self.eligible(doc, patient_id)
        ]

        if not eligible_chunks:
            return []

        tokenized_corpus = [
            tokenize(doc.page_content)
            for doc in eligible_chunks
        ]

        bm25 = BM25Okapi(tokenized_corpus)

        query_tokens = tokenize(query)
        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        query_terms = set(query_tokens)

        return [
            eligible_chunks[i]
            for i in ranked_indices
            if query_terms.intersection(tokenized_corpus[i])
        ][:k]

    def reciprocal_rank_fusion(
        self, rankings, constant=60
    ):

        scores = defaultdict(float)
        documents = {}

        for ranking in rankings:

            for rank, doc in enumerate(ranking, start=1):

                chunk_id = doc.metadata["chunk_id"]

                scores[chunk_id] += (
                    1 / (constant + rank)
                )

                documents[chunk_id] = doc

        sorted_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        return [
            documents[chunk_id]
            for chunk_id in sorted_ids
        ]

    def rerank(self, query, candidates, top_k=3):

        if not candidates:
            return []

        pairs = [
            (query, doc.page_content)
            for doc in candidates
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {
                "document": doc,
                "rerank_score": float(score)
            }
            for doc, score in ranked[:top_k]
        ]

    def retrieve(self, query, top_k=3):

        patient_ids = self.extract_patient_ids(query)

        if len(patient_ids) > 1:
            raise ValueError(
                "Please query one patient at a time."
            )

        patient_id = next(iter(patient_ids), None)

        if patient_id is not None:
            exists = any(
                doc.metadata.get("patient_id") == patient_id
                for doc in self.chunks
            )

            if not exists:
                return []

        semantic_results = self.semantic_search(
            query, patient_id
        )

        keyword_results = self.keyword_search(
            query, patient_id
        )

        fused_results = self.reciprocal_rank_fusion(
            [semantic_results, keyword_results]
        )

        final_results = self.rerank(
            query,
            fused_results[:10],
            top_k
        )

        return final_results
