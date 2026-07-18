from __future__ import annotations

import hashlib
import json
import unittest
from unittest.mock import patch

from app import competition


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class RemoteEmbeddingProviderTests(unittest.TestCase):
    def test_ollama_cache_key_keeps_backward_compatibility(self) -> None:
        text = "  保险   合规测试  "
        normalized = "保险 合规测试"
        expected = hashlib.sha256(f"bge-m3:latest\n{normalized}".encode("utf-8")).hexdigest()
        with patch.multiple(
            competition,
            REMOTE_EMBEDDING_PROVIDER="ollama",
            REMOTE_EMBEDDING_MODEL="bge-m3:latest",
            REMOTE_EMBEDDING_MAX_CHARS=900,
        ):
            self.assertEqual(competition.embedding_cache_key(text), expected)
            self.assertEqual(competition.embedding_cache_key(text, text_type="query"), expected)

    def test_qwen_cache_separates_query_and_document_roles(self) -> None:
        with patch.multiple(
            competition,
            REMOTE_EMBEDDING_PROVIDER="dashscope",
            REMOTE_EMBEDDING_MODEL="qwen3.7-text-embedding",
            REMOTE_EMBEDDING_DIMENSIONS=1024,
            REMOTE_EMBEDDING_QUERY_INSTRUCT="Retrieve insurance compliance cases.",
            REMOTE_EMBEDDING_MAX_CHARS=900,
        ):
            document_key = competition.embedding_cache_key("保证收益", text_type="document")
            query_key = competition.embedding_cache_key("保证收益", text_type="query")
            self.assertNotEqual(document_key, query_key)

    def test_openai_compatible_request_and_response(self) -> None:
        captured: dict = {}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["headers"] = dict(request.header_items())
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse(
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                }
            )

        with patch.multiple(
            competition,
            REMOTE_EMBEDDING_PROVIDER="openai",
            REMOTE_EMBEDDING_URL="https://workspace.example/compatible-mode/v1",
            REMOTE_EMBEDDING_MODEL="qwen3.7-text-embedding",
            REMOTE_EMBEDDING_API_KEY="test-key",
            REMOTE_EMBEDDING_DIMENSIONS=1024,
            REMOTE_EMBEDDING_TIMEOUT=12,
            REMOTE_EMBEDDING_RETRIES=1,
            REMOTE_EMBEDDING_STRICT=True,
            ENABLE_REMOTE_EMBEDDING=True,
        ), patch("app.competition.urllib.request.urlopen", side_effect=fake_urlopen):
            embeddings = competition.remote_embedding_request(["甲", "乙"], text_type="query")

        self.assertEqual(embeddings, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(captured["url"], "https://workspace.example/compatible-mode/v1/embeddings")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(captured["body"]["dimensions"], 1024)
        self.assertEqual(captured["body"]["input"], ["甲", "乙"])

    def test_dashscope_query_uses_role_and_instruction(self) -> None:
        captured: dict = {}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse(
                {
                    "output": {
                        "embeddings": [
                            {"text_index": 0, "embedding": [0.25, 0.75]},
                        ]
                    }
                }
            )

        with patch.multiple(
            competition,
            REMOTE_EMBEDDING_PROVIDER="dashscope",
            REMOTE_EMBEDDING_URL="https://workspace.example/api/v1",
            REMOTE_EMBEDDING_MODEL="qwen3.7-text-embedding",
            REMOTE_EMBEDDING_API_KEY="test-key",
            REMOTE_EMBEDDING_DIMENSIONS=1024,
            REMOTE_EMBEDDING_QUERY_INSTRUCT="Retrieve relevant insurance enforcement cases.",
            REMOTE_EMBEDDING_TIMEOUT=12,
            REMOTE_EMBEDDING_RETRIES=1,
            REMOTE_EMBEDDING_STRICT=True,
            ENABLE_REMOTE_EMBEDDING=True,
        ), patch("app.competition.urllib.request.urlopen", side_effect=fake_urlopen):
            embeddings = competition.remote_embedding_request(["查询"], text_type="query")

        self.assertEqual(embeddings, [[0.25, 0.75]])
        self.assertTrue(captured["url"].endswith("/services/embeddings/text-embedding/text-embedding"))
        self.assertEqual(captured["body"]["parameters"]["text_type"], "query")
        self.assertEqual(
            captured["body"]["parameters"]["instruct"],
            "Retrieve relevant insurance enforcement cases.",
        )

    def test_query_embedding_strict_mode_does_not_silently_fallback(self) -> None:
        index = {
            "embedding_matrix": [[1.0, 0.0]],
            "embedding_provider": "remote_dashscope_qwen3_7_text_embedding",
        }
        with patch.object(competition, "REMOTE_EMBEDDING_STRICT", True), patch.object(
            competition,
            "remote_embed_texts",
            side_effect=RuntimeError("remote unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "remote unavailable"):
                competition.embedding_similarity_scores("查询", index)

    def test_query_embedding_non_strict_mode_can_fallback(self) -> None:
        index = {
            "embedding_matrix": [[1.0, 0.0]],
            "embedding_provider": "remote_dashscope_qwen3_7_text_embedding",
        }
        with patch.object(competition, "REMOTE_EMBEDDING_STRICT", False), patch.object(
            competition,
            "remote_embed_texts",
            side_effect=RuntimeError("remote unavailable"),
        ):
            self.assertEqual(competition.embedding_similarity_scores("查询", index), [])


if __name__ == "__main__":
    unittest.main()
