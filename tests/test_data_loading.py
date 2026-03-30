"""
Unit tests for InfoTabS data loading and tensor construction.

Design philosophy
-----------------
* Zero network I/O — the tokenizer is replaced by a
  :class:`unittest.mock.MagicMock` that returns pre-fabricated tensors.
* Tests verify *contracts* (shapes, dtypes, label encoding), not
  implementation details, so they remain valid after refactors.
* Each test is fully independent; fixtures are function-scoped.

Run with::

    pytest tests/test_data_loading.py -v
    pytest tests/test_data_loading.py -v --cov=src/data_modules
"""
from __future__ import annotations

import logging
from typing import Dict
from unittest.mock import MagicMock

import pandas as pd
import pytest
import torch
from transformers import TapasTokenizer

# Module under test
from src.data_modules.infotabs_dm import (
    ID_TO_LABEL,
    LABEL_VOCAB,
    InfoTabSDataset,
    InfoTabSEntry,
    _table_json_to_dataframe,
)

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
_SEQ_LEN = 128
_TAPAS_TOKEN_TYPE_DIMS = 7  # TAPAS encodes 7 segment dimensions per token


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_dummy_entry(label: str = "E") -> InfoTabSEntry:
    """Construct a minimal :class:`InfoTabSEntry` for testing.

    Args:
        label: One of ``"E"``, ``"C"``, ``"N"``.

    Returns:
        An :class:`InfoTabSEntry` with a trivial single-row DataFrame.
    """
    table_df = pd.DataFrame(
        {
            "Name": ["Jane Doe"],
            "Occupation": ["Researcher"],
            "Nationality": ["American"],
        }
    )
    return InfoTabSEntry(
        table_id="test_table_001",
        hypothesis="Jane Doe is a researcher from the United States.",
        label=label,
        table_df=table_df,
    )


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    """Return a :class:`MagicMock` that mimics :class:`TapasTokenizer`.

    The mock's ``__call__`` returns a dict of fixed-size tensors that
    mirror the true tokenizer output shape, allowing tests to run without
    downloading any model weights.

    The ``squeeze(0)`` in :meth:`InfoTabSDataset.__getitem__` expects the
    tokenizer to return tensors with a leading batch dimension of 1.

    Returns:
        A mock tokenizer whose return value contains:

        * ``input_ids``       — ``(1, SEQ_LEN)`` torch.long
        * ``attention_mask``  — ``(1, SEQ_LEN)`` torch.long
        * ``token_type_ids``  — ``(1, SEQ_LEN, 7)`` torch.long
    """
    tok = MagicMock(spec=TapasTokenizer)
    tok.return_value = {
        "input_ids": torch.ones(1, _SEQ_LEN, dtype=torch.long),
        "attention_mask": torch.ones(1, _SEQ_LEN, dtype=torch.long),
        "token_type_ids": torch.zeros(
            1, _SEQ_LEN, _TAPAS_TOKEN_TYPE_DIMS, dtype=torch.long
        ),
    }
    return tok


# ── Tests: InfoTabSEntry ──────────────────────────────────────────────────────

class TestInfoTabSEntry:
    """Unit tests for :class:`InfoTabSEntry` construction."""

    def test_valid_label_stored(self) -> None:
        """label attribute should be stored verbatim."""
        entry = _make_dummy_entry("C")
        assert entry.label == "C"

    def test_label_id_matches_vocab(self) -> None:
        """label_id must equal LABEL_VOCAB[label] for all valid labels."""
        for label_str, expected_id in LABEL_VOCAB.items():
            entry = _make_dummy_entry(label_str)
            assert entry.label_id == expected_id, (
                f"label='{label_str}' → expected id={expected_id}, "
                f"got {entry.label_id}"
            )

    def test_invalid_label_raises(self) -> None:
        """Constructing an entry with an unknown label must raise KeyError."""
        with pytest.raises(KeyError, match="Unknown label"):
            _make_dummy_entry(label="X")


# ── Tests: InfoTabSDataset ────────────────────────────────────────────────────

class TestInfoTabSDataset:
    """Unit tests for :class:`InfoTabSDataset`."""

    # ── __len__ ───────────────────────────────────────────────────────────────

    def test_dataset_length(self, mock_tokenizer: MagicMock) -> None:
        """``len(dataset)`` must equal the number of entries provided."""
        entries = [_make_dummy_entry() for _ in range(7)]
        dataset = InfoTabSDataset(entries, mock_tokenizer, max_length=_SEQ_LEN)
        assert len(dataset) == 7

    def test_empty_dataset_length(self, mock_tokenizer: MagicMock) -> None:
        """An empty entry list should produce a zero-length dataset."""
        dataset = InfoTabSDataset([], mock_tokenizer, max_length=_SEQ_LEN)
        assert len(dataset) == 0

    # ── Tensor shapes ─────────────────────────────────────────────────────────

    def test_input_ids_shape(self, mock_tokenizer: MagicMock) -> None:
        """input_ids must be a 1-D tensor of length max_length."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        item: Dict[str, torch.Tensor] = dataset[0]
        assert item["input_ids"].shape == torch.Size([_SEQ_LEN]), (
            f"Expected shape [{_SEQ_LEN}], got {item['input_ids'].shape}"
        )

    def test_attention_mask_shape(self, mock_tokenizer: MagicMock) -> None:
        """attention_mask must be a 1-D tensor of length max_length."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        item = dataset[0]
        assert item["attention_mask"].shape == torch.Size([_SEQ_LEN])

    def test_token_type_ids_shape(self, mock_tokenizer: MagicMock) -> None:
        """token_type_ids must be (max_length, 7) — TAPAS 7-dim encoding."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        item = dataset[0]
        expected = torch.Size([_SEQ_LEN, _TAPAS_TOKEN_TYPE_DIMS])
        assert item["token_type_ids"].shape == expected, (
            f"TAPAS token_type_ids: expected {expected}, "
            f"got {item['token_type_ids'].shape}"
        )

    def test_label_is_scalar(self, mock_tokenizer: MagicMock) -> None:
        """labels must be a zero-dimensional (scalar) tensor."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        item = dataset[0]
        assert item["labels"].shape == torch.Size([]), (
            f"Expected scalar label tensor, got shape {item['labels'].shape}"
        )

    # ── Tensor dtypes ─────────────────────────────────────────────────────────

    def test_all_tensors_are_long(self, mock_tokenizer: MagicMock) -> None:
        """Every tensor in a dataset item must be dtype torch.long (int64)."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        item = dataset[0]
        for key, tensor in item.items():
            assert tensor.dtype == torch.long, (
                f"Key '{key}': expected torch.long, got {tensor.dtype}"
            )

    # ── Label encoding ────────────────────────────────────────────────────────

    @pytest.mark.parametrize(
        "label_str, expected_id",
        list(LABEL_VOCAB.items()),
        ids=list(LABEL_VOCAB.keys()),
    )
    def test_label_encoding_all_classes(
        self,
        mock_tokenizer: MagicMock,
        label_str: str,
        expected_id: int,
    ) -> None:
        """labels tensor value must match LABEL_VOCAB for all 3 classes."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry(label_str)], mock_tokenizer, max_length=_SEQ_LEN
        )
        item = dataset[0]
        assert item["labels"].item() == expected_id, (
            f"Label '{label_str}' → expected id={expected_id}, "
            f"got {item['labels'].item()}"
        )

    # ── Tokenizer called correctly ────────────────────────────────────────────

    def test_tokenizer_called_with_correct_kwargs(
        self, mock_tokenizer: MagicMock
    ) -> None:
        """The tokenizer must receive max_length, padding, and truncation args."""
        dataset = InfoTabSDataset(
            [_make_dummy_entry()], mock_tokenizer, max_length=_SEQ_LEN
        )
        _ = dataset[0]
        _, kwargs = mock_tokenizer.call_args
        assert kwargs.get("max_length") == _SEQ_LEN
        assert kwargs.get("padding") == "max_length"
        assert kwargs.get("truncation") is True
        assert kwargs.get("return_tensors") == "pt"


# ── Tests: helper functions ───────────────────────────────────────────────────

class TestTableJsonToDataframe:
    """Unit tests for the :func:`_table_json_to_dataframe` helper."""

    def test_output_is_dataframe(self) -> None:
        """Output should be a pandas DataFrame."""
        raw = {"Country": "USA", "Capital": "Washington D.C."}
        df = _table_json_to_dataframe(raw)
        assert isinstance(df, pd.DataFrame)

    def test_single_row(self) -> None:
        """InfoTabS infoboxes map to exactly one row."""
        raw = {"Country": "USA", "Capital": "Washington D.C.", "Population": 331000000}
        df = _table_json_to_dataframe(raw)
        assert df.shape == (1, 3), f"Expected (1, 3), got {df.shape}"

    def test_values_are_strings(self) -> None:
        """All cell values must be cast to str for TAPAS compatibility."""
        raw = {"Count": 42, "Name": "Alice", "Active": True}
        df = _table_json_to_dataframe(raw)
        for col in df.columns:
            assert df[col].dtype == object, (
                f"Column '{col}' should be object dtype (str), "
                f"got {df[col].dtype}"
            )

    def test_column_names_preserved(self) -> None:
        """Column names must match the infobox attribute keys exactly."""
        raw = {"Birth Place": "New York", "Year": "1990"}
        df = _table_json_to_dataframe(raw)
        assert list(df.columns) == list(raw.keys())
