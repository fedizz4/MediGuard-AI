"""
Unit tests for Pydantic v2 DTO validation and algorithmic logic (RRF Fusion).
Fast, isolated, zero network I/O.
"""
import pytest
from pydantic import ValidationError
from schemas import QueryRequest, ChunkCitation


class TestPydanticDTOValidation:
    """Verifies strict validation constraints of Pydantic v2 schemas."""

    def test_query_request_valid(self):
        """Valid query payload should parse correctly."""
        req = QueryRequest(
            prompt="Quel est le protocole de thrombolyse pour un AVC ischémique ?",
            top_k=5
        )
        assert req.prompt == "Quel est le protocole de thrombolyse pour un AVC ischémique ?"
        assert req.top_k == 5
        assert len(req.session_id) > 0  # auto-generated UUID

    def test_query_request_empty_prompt_raises(self):
        """Empty or whitespace-only prompt must raise ValidationError."""
        with pytest.raises(ValidationError):
            QueryRequest(prompt="   ")

    def test_query_request_top_k_bounds(self):
        """Top-k outside [1, 20] must fail validation."""
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Test question valide", top_k=0)
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Test question valide", top_k=25)

    def test_chunk_citation_immutability(self):
        """ChunkCitation DTO should be frozen and immutable."""
        citation = ChunkCitation(
            chunk_id="has_avc_parcours_chunk_101",
            document_id="avc_parcours.pdf",
            score=0.95,
            content_snippet="La thrombolyse par alteplase...",
            metadata={"source_type": "has_protocol", "page": 14}
        )
        assert citation.chunk_id == "has_avc_parcours_chunk_101"
        with pytest.raises(ValidationError):
            # Attempt mutation on frozen model
            citation.score = 0.50


class TestAlgorithmicFusion:
    """Unit tests for the Reciprocal Rank Fusion (RRF) calculation."""

    @staticmethod
    def calculate_rrf(dense_ranks: dict, sparse_ranks: dict, k: int = 60) -> dict:
        """Helper computing RRF score for documents."""
        scores = {}
        all_docs = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        for doc in all_docs:
            score = 0.0
            if doc in dense_ranks:
                score += 1.0 / (k + dense_ranks[doc])
            if doc in sparse_ranks:
                score += 1.0 / (k + sparse_ranks[doc])
            scores[doc] = round(score, 6)
        return scores

    def test_rrf_scoring_order(self):
        """Document appearing top in both rankings must have highest RRF score."""
        dense_ranks = {"avc_thrombolyse": 1, "avc_imagerie": 2, "coronarienne": 3}
        sparse_ranks = {"avc_thrombolyse": 1, "coronarienne": 2, "diabete": 3}
        scores = self.calculate_rrf(dense_ranks, sparse_ranks, k=60)
        # avc_thrombolyse: 1/(60+1) + 1/(60+1) = 2/61 ~ 0.032787
        assert scores["avc_thrombolyse"] > scores["avc_imagerie"]
        assert scores["avc_thrombolyse"] > scores["coronarienne"]
        assert scores["coronarienne"] > scores["diabete"]
