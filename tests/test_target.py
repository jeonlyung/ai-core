"""AICORE_GPU_YN 하나로 GPU 서버 ↔ 로컬(Ollama) 전환."""

from __future__ import annotations

import pytest

from app.config import Settings

BASE = {"gpu_llm_base_url": "https://gpu.example/v1", "gpu_model": "google/gemma-4-12B-it",
        "local_llm_base_url": "http://ollama:11434/v1", "local_model": "gemma3:4b"}


def test_y_uses_gpu_server_for_all_purposes():
    s = Settings(gpu_yn="y", **BASE)
    assert s.llm_base_url == "https://gpu.example/v1" and s.llm_target == "GPU"
    assert {s.model_answer, s.model_classify, s.model_summarize, s.model_vision} == {"google/gemma-4-12B-it"}


def test_n_uses_local_ollama():
    s = Settings(gpu_yn="N", **BASE)
    assert s.llm_base_url == "http://ollama:11434/v1" and s.llm_target == "LOCAL"
    assert {s.model_answer, s.model_classify, s.model_summarize, s.model_vision} == {"gemma3:4b"}


def test_empty_keeps_individual_settings():
    s = Settings(gpu_yn="", llm_base_url="http://x/v1", model_answer="a", **BASE)
    assert s.llm_base_url == "http://x/v1" and s.model_answer == "a" and s.llm_target == "CUSTOM"


def test_bad_value_or_missing_gpu_address_fails_fast():
    with pytest.raises(ValueError):
        Settings(gpu_yn="maybe", **BASE)
    with pytest.raises(ValueError):
        Settings(gpu_yn="Y", gpu_llm_base_url="", gpu_model="m")
