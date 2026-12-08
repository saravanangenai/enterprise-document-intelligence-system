import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import httpx
from fastapi import HTTPException
from groq import RateLimitError as GroqRateLimit
from openai import RateLimitError as OpenAIRateLimit

from app.ai_module.document_ingestion import make_embedder
from app.ai_module.retrieval import IndexService
from app.config.config import Settings
from app.utils.model_provider import ModelProvider
from app.utils.provider_errors import provider_failure


class ModelProviderConfigTests(unittest.TestCase):
    def test_defaults_to_openai_for_llm_and_embeddings(self):
        environment = {"OPENAI_API_KEY": "test-openai-key", "GROQ_API_KEY": "test-groq-key"}
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.llm_provider, "openai")
        self.assertEqual(settings.chat_provider, "openai")
        self.assertEqual(settings.embedding_provider, "openai")
        self.assertEqual(ModelProvider(settings).model.model_name, "gpt-4.1-mini")

    def test_openai_key_is_always_required_for_embeddings(self):
        environment = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-groq-key"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY required"):
                Settings.from_env()

    def test_groq_requires_its_own_key(self):
        environment = {"LLM_PROVIDER": "groq", "OPENAI_API_KEY": "test-openai-key"}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY required"):
                Settings.from_env()

    def test_unsupported_providers_are_rejected(self):
        base = {"OPENAI_API_KEY": "o", "GROQ_API_KEY": "g"}
        for name, value, message in (
            ("LLM_PROVIDER", "unsupported", "LLM_PROVIDER must be groq or openai"),
            ("CHAT_LLM_PROVIDER", "unsupported", "CHAT_LLM_PROVIDER must be groq or openai"),
            ("EMBEDDING_PROVIDER", "unsupported", "EMBEDDING_PROVIDER must be openai"),
        ):
            with self.subTest(setting=name, value=value), patch.dict(os.environ, {**base, name: value}, clear=True):
                with self.assertRaisesRegex(ValueError, message):
                    Settings.from_env()

    def test_selected_provider_uses_its_configured_model(self):
        for provider, variable, model_id in (("openai", "OPENAI_CHAT_MODEL", "gpt-4.1"), ("groq", "GROQ_CHAT_MODEL", "llama-test")):
            environment = {
                "LLM_PROVIDER": provider,
                "OPENAI_API_KEY": "test-openai-key",
                "GROQ_API_KEY": "test-groq-key",
                variable: model_id,
            }
            with self.subTest(provider=provider), patch.dict(os.environ, environment, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.llm_provider, provider)
                model = ModelProvider(settings).model
                configured = model.runnable.model_name if provider == "groq" else model.model_name
                self.assertEqual(configured, model_id)

    def test_groq_defaults_to_gpt_oss_120b_with_20b_fallback(self):
        environment = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "g", "OPENAI_API_KEY": "o"}
        with patch.dict(os.environ, environment, clear=True):
            model = ModelProvider(Settings.from_env()).model
        self.assertEqual(model.runnable.model_name, "openai/gpt-oss-120b")
        self.assertEqual([fallback.model_name for fallback in model.fallbacks], ["openai/gpt-oss-20b"])

    def test_chat_override_can_use_a_different_provider(self):
        environment = {
            "LLM_PROVIDER": "openai",
            "CHAT_LLM_PROVIDER": "groq",
            "GROQ_API_KEY": "test-groq-key",
            "OPENAI_API_KEY": "test-openai-key",
        }
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.llm_provider, "openai")
        self.assertEqual(settings.chat_provider, "groq")

    def test_all_providers_share_generation_settings(self):
        base = Settings(
            groq_api_key="test", openai_api_key="test",
            model_temperature=0.2, model_timeout_seconds=23, model_max_retries=2,
        )
        for provider in ("groq", "openai"):
            with self.subTest(provider=provider):
                model = ModelProvider(replace(base, llm_provider=provider)).model
                if provider == "groq":
                    model = model.runnable
                self.assertEqual(model.temperature, 0.2)
                self.assertEqual(getattr(model, "request_timeout", getattr(model, "timeout", None)), 23)
                self.assertEqual(model.max_retries, 2)

    def test_rate_limit_errors_are_provider_neutral(self):
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
        failures = [provider_failure(error) for error in (
            GroqRateLimit("private details", response=response, body={}),
            OpenAIRateLimit("private details", response=response, body={}),
        )]
        self.assertEqual(failures[0], failures[1])
        self.assertEqual(failures[0].status_code, 429)
        self.assertNotIn("private details", failures[0].detail)

    def test_openai_embeddings_use_small_model_with_768_dimensions(self):
        environment = {"OPENAI_API_KEY": "test-openai-key"}
        with patch.dict(os.environ, environment, clear=True):
            settings = Settings.from_env()

        embedder = make_embedder(settings)
        self.assertEqual(embedder.model, "text-embedding-3-small")
        self.assertEqual(embedder.dimensions, 768)
        self.assertFalse(embedder.check_embedding_ctx_length)
        self.assertEqual(embedder.request_timeout, settings.model_timeout_seconds)
        self.assertEqual(embedder.max_retries, settings.model_max_retries)

    def test_openai_embedding_dimensions_are_configurable_and_validated(self):
        base = {"OPENAI_API_KEY": "o"}
        with patch.dict(os.environ, {**base, "OPENAI_EMBEDDING_DIMENSIONS": "512"}, clear=True):
            self.assertEqual(Settings.from_env().openai_embedding_dimensions, 512)
        with patch.dict(os.environ, {**base, "OPENAI_EMBEDDING_DIMENSIONS": "0"}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_EMBEDDING_DIMENSIONS"):
                Settings.from_env()

    def test_index_profile_records_openai_model_and_dimensions(self):
        index = IndexService.__new__(IndexService)
        index.settings = Settings(openai_api_key="o")
        self.assertEqual(index._check_index({"documents": []}), "openai:text-embedding-3-small:768")

    def test_knowledge_base_from_another_embedding_model_asks_for_a_rebuild(self):
        index = IndexService.__new__(IndexService)
        index.settings = Settings(openai_api_key="o")
        old = {"documents": [{"name": "kyc.txt"}], "vector_backend": "chroma",
               "embedding_profile": "legacy-provider:legacy-model"}
        with self.assertRaises(HTTPException) as raised:
            index._check_index(old)
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("new knowledge base", raised.exception.detail)
