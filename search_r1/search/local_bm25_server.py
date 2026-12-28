"""Lightweight in-memory BM25 retrieval server.

This implements the same /retrieve HTTP contract as retrieval_server.py so it can
be used for quick end-to-end checks without faiss, pyserini, or an embedding model.
It is intended for small local corpora such as example/corpus.jsonl.
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from typing import List, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    def __init__(self, corpus_path: str, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = []

        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.documents.append(json.loads(line))

        if not self.documents:
            raise ValueError(f"Corpus is empty: {corpus_path}")

        self.doc_lengths = []
        self.postings = defaultdict(list)

        for doc_idx, doc in enumerate(self.documents):
            tokens = tokenize(doc["contents"])
            tf = Counter(tokens)
            self.doc_lengths.append(len(tokens))
            for term, count in tf.items():
                self.postings[term].append((doc_idx, count))

        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        self.num_documents = len(self.documents)

    def _idf(self, term: str) -> float:
        df = len(self.postings.get(term, []))
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.num_documents - df + 0.5) / (df + 0.5))

    def search(self, query: str, topk: int):
        query_terms = tokenize(query)
        scores = defaultdict(float)

        for term in query_terms:
            idf = self._idf(term)
            if idf == 0.0:
                continue
            for doc_idx, tf in self.postings[term]:
                doc_len = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * doc_len / self.avg_doc_length
                )
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))

        if not ranked:
            # Keep the API usable for out-of-vocabulary queries.
            ranked = [(idx, 0.0) for idx in range(min(topk, self.num_documents))]

        results = []
        for doc_idx, score in ranked[:topk]:
            results.append({"document": self.documents[doc_idx], "score": float(score)})
        return results


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False


def create_app(corpus_path: str, default_topk: int) -> FastAPI:
    retriever = BM25Retriever(corpus_path)
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": retriever.num_documents}

    @app.post("/retrieve")
    def retrieve_endpoint(request: QueryRequest):
        topk = request.topk or default_topk
        response = []
        for query in request.queries:
            hits = retriever.search(query, topk)
            if request.return_scores:
                response.append(hits)
            else:
                response.append([hit["document"] for hit in hits])
        return {"result": response}

    return app


def main():
    parser = argparse.ArgumentParser(description="Launch a lightweight local BM25 retriever.")
    parser.add_argument("--corpus_path", type=str, default="example/corpus.jsonl")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    app = create_app(args.corpus_path, args.topk)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
