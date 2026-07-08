from pathlib import Path
from unittest.mock import MagicMock

import pytest
from transformers import WhisperProcessor, WhisperFeatureExtractor

from speech_to_text_finetune.data_process import load_dataset_from_dataset_id


@pytest.fixture(scope="session")
def example_config_path():
    return str(Path(__file__).parent.parent / "tests/e2e/config.yaml")


@pytest.fixture(scope="session")
def custom_data_path():
    return str(Path(__file__).parent.parent / "example_data/custom")


@pytest.fixture(scope="session")
def local_common_voice_data_path():
    return str(
        Path(__file__).parent.parent / "example_data/example_cv_dataset/language_id/"
    )


@pytest.fixture(scope="session")
def custom_dataset_half_split(custom_data_path):
    return load_dataset_from_dataset_id(dataset_id=custom_data_path)[0]


class StubFeatureExtractor:
    def __init__(self):
        self.sampling_rate = 16000


class StubWhisperProcessor:
    def __init__(self):
        self.feature_extractor = StubFeatureExtractor()

    def __call__(self, audio, sampling_rate, text):
        return {
            "input_features": [[0.1] * 80],
            "labels": text,
            "sentence": text,
            "input_length": len(audio) / sampling_rate,
        }


@pytest.fixture
def mock_whisper_processor():
    return StubWhisperProcessor()

