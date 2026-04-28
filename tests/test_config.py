from config import AppConfig


def test_default_config_has_safe_retrieval_settings():
    config = AppConfig()

    assert config.chunk_size > config.chunk_overlap
    assert config.retriever_k >= 1
    assert 0 <= config.temperature <= 1
