from uuid import NAMESPACE_URL, uuid5

import pytest
import tiktoken

from nyaya.config import Settings
from nyaya.models import Chunk


@pytest.fixture
def baseline_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    offline = tiktoken.Encoding(
        name="baseline_test_bytes",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([value]): value for value in range(256)},
        special_tokens={},
    )
    monkeypatch.setattr("nyaya.llm.tiktoken.get_encoding", lambda _: offline)
    return Settings(_env_file=None, llm_prompt_token_budget=8192)


@pytest.fixture
def sample_sources() -> list[Chunk]:
    return [
        Chunk(
            id=str(uuid5(NAMESPACE_URL, f"fixture:{number}")),
            act="Bharatiya Nyaya Sanhita",
            year=2023,
            chapter="XVII",
            section_no=str(number),
            section_title="Fixture title",
            text=f"Section {number}: Source fixture text.",
            source_url="https://example.org/laws.pdf",
            page_start=number - 317,
        )
        for number in range(318, 323)
    ]
