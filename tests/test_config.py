import pytest
from pydantic import ValidationError

from ragkit.config import BannedModelError, Settings, assert_model_allowed, validate_startup


@pytest.mark.parametrize(
    "name",
    [
        "llama-3.3-70b-versatile",
        "llama-3.1-70b",
        "llama-3.1-70b-versatile",
        "meta-llama/Llama-3.3-70B-Versatile",
        "LLAMA-3.3-70B-SPECDEC",
    ],
)
def test_banned_models_rejected(name):
    with pytest.raises(BannedModelError):
        assert_model_allowed(name)


def test_settings_reject_banned_generation_and_judge():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, groq_model="llama-3.3-70b-versatile")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, groq_judge_model="llama-3.1-70b")


def test_defaults_are_allowed():
    s = Settings(_env_file=None)
    assert_model_allowed(s.groq_model)
    assert_model_allowed(s.groq_judge_model)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_startup_requires_key():
    with pytest.raises(RuntimeError):
        validate_startup(Settings(_env_file=None, groq_api_key=""))
    validate_startup(Settings(_env_file=None, groq_api_key=""), require_key=False)
