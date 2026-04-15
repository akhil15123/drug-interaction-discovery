"""
PubMed RAG pipeline.
Searches PubMed for relevant papers, embeds abstracts, and retrieves
the top-k most relevant passages for a given drug pair query.
"""

import os
import time
import numpy as np
import faiss
from pathlib import Path
from typing import Optional
from loguru import logger

from Bio import Entrez
from sentence_transformers import SentenceTransformer


Entrez.email = os.getenv("NCBI_EMAIL", "user@example.com")
NCBI_API_KEY = os.getenv("NCBI_API_KEY")


class PubMedSearcher:
    def __init__(self, max_results: int = 20):
        self.max_results = max_results

    def search(self, query: str) -> list[str]:
        """Return PubMed IDs for a query string."""
        kwargs = {"db": "pubmed", "term": query, "retmax": self.max_results, "sort": "relevance"}
        if NCBI_API_KEY:
            kwargs["api_key"] = NCBI_API_KEY
        try:
            handle = Entrez.esearch(**kwargs)
            record = Entrez.read(handle)
            handle.close()
            return record["IdList"]
        except Exception as e:
            logger.error(f"PubMed search failed: {e}")
            return []

    def fetch_abstracts(self, pmids: list[str]) -> list[dict]:
        """Fetch title + abstract for a list of PMIDs."""
        if not pmids:
            return []
        try:
            handle = Entrez.efetch(
                db="pubmed", id=",".join(pmids), rettype="abstract", retmode="xml"
            )
            records = Entrez.read(handle)
            handle.close()
        except Exception as e:
            logger.error(f"PubMed fetch failed: {e}")
            return []

        articles = []
        for rec in records.get("PubmedArticle", []):
            try:
                medline = rec["MedlineCitation"]
                article = medline["Article"]
                pmid = str(medline["PMID"])
                title = str(article.get("ArticleTitle", ""))
                abstract_texts = article.get("Abstract", {}).get("AbstractText", [])
                abstract = " ".join(str(t) for t in abstract_texts)
                articles.append({"pmid": pmid, "title": title, "abstract": abstract})
            except Exception:
                continue
        return articles


class EmbeddingIndex:
    """FAISS vector index over PubMed abstracts."""

    def __init__(self, model_name: str = "allenai-specter"):
        self.model = SentenceTransformer(model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.docs: list[dict] = []

    def build(self, articles: list[dict]):
        texts = [f"{a['title']} {a['abstract']}" for a in articles]
        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.docs = articles
        logger.info(f"Built FAISS index with {len(articles)} abstracts")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if self.index is None or len(self.docs) == 0:
            return []
        q_emb = self.model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype=np.float32)
        scores, idxs = self.index.search(q_emb, min(top_k, len(self.docs)))
        return [
            {**self.docs[i], "score": float(scores[0][j])}
            for j, i in enumerate(idxs[0])
            if i < len(self.docs)
        ]

    def save(self, dir_path: str):
        p = Path(dir_path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "index.faiss"))
        import json
        (p / "docs.json").write_text(json.dumps(self.docs))

    def load(self, dir_path: str):
        import json
        p = Path(dir_path)
        self.index = faiss.read_index(str(p / "index.faiss"))
        self.docs = json.loads((p / "docs.json").read_text())


class DrugInteractionRAG:
    """
    Full RAG pipeline for drug interaction evidence retrieval.

    Usage:
        rag = DrugInteractionRAG()
        rag.build_index("Warfarin", "Aspirin")
        docs = rag.retrieve("mechanism of warfarin aspirin interaction CYP2C9")
    """

    def __init__(self):
        self.searcher = PubMedSearcher(max_results=30)
        self.index = EmbeddingIndex()

    def build_index(self, drug_a: str, drug_b: str):
        query = f"{drug_a} {drug_b} drug interaction pharmacokinetics"
        logger.info(f"Searching PubMed: {query}")
        pmids = self.searcher.search(query)
        articles = self.searcher.fetch_abstracts(pmids)
        if articles:
            self.index.build(articles)
        else:
            logger.warning("No PubMed articles found")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        return self.index.retrieve(query, top_k=top_k)

    def format_context(self, drug_a: str, drug_b: str, top_k: int = 5) -> str:
        """Return a formatted string of retrieved evidence for the LLM."""
        query = f"{drug_a} {drug_b} interaction mechanism safety"
        docs = self.retrieve(query, top_k=top_k)
        if not docs:
            return "No relevant literature found."
        lines = []
        for i, doc in enumerate(docs, 1):
            lines.append(f"[{i}] PMID:{doc['pmid']} (score={doc['score']:.3f})")
            lines.append(f"    {doc['title']}")
            if doc["abstract"]:
                lines.append(f"    {doc['abstract'][:300]}...")
        return "\n".join(lines)
