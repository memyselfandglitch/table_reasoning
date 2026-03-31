"""
InfoTabS DataModule — PyTorch Lightning.

Handles the full data pipeline for the InfoTabS Tabular NLI benchmark:
loading JSON annotations, converting Wikipedia infobox tables to
pandas DataFrames, TAPAS tokenization, and DataLoader creation.

InfoTabS label schema
---------------------
    "E"  → 0   Entailment   (hypothesis is supported by the table)
    "C"  → 1   Contradiction (hypothesis is refuted by the table)
    "N"  → 2   Neutral       (hypothesis cannot be verified)

Dataset layout expected on disk
--------------------------------
    data/processed/
        train.json          # list of annotation dicts
        dev.json
        test.json
        tables/
            <table_id>.json  # single-level key-value infobox dict

References
----------
    Gupta et al. (2020). "InfoTabS: Inferring Information from Tables
    as Semi-structured Data." ACL 2020.
    https://arxiv.org/abs/2005.06117
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from transformers import TapasTokenizer

log = logging.getLogger(__name__)

# ── Label vocabulary ──────────────────────────────────────────────────────────
LABEL_VOCAB: Dict[str, int] = {
    "E": 0,  # Entailment
    "C": 1,  # Contradiction
    "N": 2,  # Neutral
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_VOCAB.items()}


# ── Data container ────────────────────────────────────────────────────────────

class InfoTabSEntry:
    """Typed container for a single InfoTabS annotation.

    Args:
        table_id: Unique identifier for the Wikipedia infobox table.
        hypothesis: Natural language statement to verify against the table.
        label: Ground-truth label string — one of ``"E"``, ``"C"``, ``"N"``.
        table_df: Single-row :class:`pandas.DataFrame` representing the
            infobox (column = attribute name, cell = attribute value).

    Attributes:
        label_id: Integer encoding of ``label`` derived from
            :data:`LABEL_VOCAB`.

    Raises:
        KeyError: If ``label`` is not in :data:`LABEL_VOCAB`.
    """

    def __init__(
        self,
        table_id: str,
        hypothesis: str,
        label: str,
        table_df: pd.DataFrame,
    ) -> None:
        if label not in LABEL_VOCAB:
            raise KeyError(
                f"Unknown label '{label}'. Expected one of {list(LABEL_VOCAB)}."
            )
        self.table_id: str = table_id
        self.hypothesis: str = hypothesis
        self.label: str = label
        self.label_id: int = LABEL_VOCAB[label]
        self.table_df: pd.DataFrame = table_df


# ── Dataset ───────────────────────────────────────────────────────────────────

class InfoTabSDataset(Dataset):
    """PyTorch Dataset for InfoTabS Tabular NLI.

    Tokenises hypothesis–table pairs with :class:`~transformers.TapasTokenizer`
    and returns tensors ready for :class:`~transformers.TapasForSequenceClassification`.

    TAPAS ``token_type_ids`` shape: ``(seq_len, 7)`` — the 7 segment dimensions
    encode (segment, column_id, row_id, prev_label, column_rank,
    inv_column_rank, numeric_relation).

    Args:
        entries: Pre-parsed list of :class:`InfoTabSEntry` objects.
        tokenizer: A loaded :class:`~transformers.TapasTokenizer` instance.
        max_length: Token sequence length for padding/truncation (max 512).

    Example:
        >>> dataset = InfoTabSDataset(entries, tokenizer, max_length=512)
        >>> sample = dataset[0]
        >>> sample["input_ids"].shape
        torch.Size([512])
        >>> sample["token_type_ids"].shape
        torch.Size([512, 7])
    """

    def __init__(
        self,
        entries: List[InfoTabSEntry],
        tokenizer: TapasTokenizer,
        max_length: int = 512,
    ) -> None:
        self._entries = entries
        self._tokenizer = tokenizer
        self._max_length = max_length
        log.info(
            "InfoTabSDataset initialised — %d examples, max_length=%d.",
            len(entries),
            max_length,
        )

    def __len__(self) -> int:
        """Return the total number of examples."""
        return len(self._entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Tokenise and return the example at position ``idx``.

        Args:
            idx: Zero-based index into the dataset.

        Returns:
            A dictionary with the following keys and shapes:

            ``input_ids``
                ``(max_length,)`` — ``torch.long``
            ``attention_mask``
                ``(max_length,)`` — ``torch.long``
            ``token_type_ids``
                ``(max_length, 7)`` — ``torch.long``  (TAPAS-specific)
            ``labels``
                ``()`` scalar — ``torch.long``
        """
        entry = self._entries[idx]

        encoding = self._tokenizer(
            table=entry.table_df,
            queries=entry.hypothesis,
            max_length=self._max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),           # (L,)
            "attention_mask": encoding["attention_mask"].squeeze(0), # (L,)
            "token_type_ids": encoding["token_type_ids"].squeeze(0), # (L, 7)
            "labels": torch.tensor(entry.label_id, dtype=torch.long),  # ()
        }


# ── I/O helpers ───────────────────────────────────────────────────────────────

def _table_json_to_dataframe(raw: Dict[str, Any]) -> pd.DataFrame:
    """Convert a flat InfoTabS infobox dict to a single-row DataFrame.

    InfoTabS tables are Wikipedia infoboxes stored as ``{attribute: value}``
    dicts. TAPAS expects a :class:`pandas.DataFrame` where each column is
    an attribute and cells are string values.

    Args:
        raw: A flat ``{str: Any}`` dict loaded from ``<table_id>.json``.

    Returns:
        A single-row DataFrame with all values cast to ``str``.
    """
    return pd.DataFrame({k: [str(v)] for k, v in raw.items()})


def _load_entries(
    annotation_file: Path,
    tables_dir: Path,
    max_examples: Optional[int] = None,
) -> List[InfoTabSEntry]:
    """Parse an InfoTabS annotation JSON file into a list of entries.

    Args:
        annotation_file: Path to a split annotation file
            (e.g., ``data/processed/train.json``). Expected to contain
            a JSON list of dicts with at minimum the keys
            ``table_id``, ``hypothesis``, and ``label``.
        tables_dir: Directory holding per-table JSON files named
            ``<table_id>.json``.
        max_examples: Optional cap on loaded entries, useful for quick
            sanity checks before full training runs.

    Returns:
        List of :class:`InfoTabSEntry` objects. Annotations whose
        table file is missing are **skipped** with a warning.

    Raises:
        FileNotFoundError: If ``annotation_file`` does not exist.
    """
    if not annotation_file.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_file}\n"
            "Run the InfoTabS download script first, or verify 'data.processed_dir'."
        )

    with annotation_file.open("r", encoding="utf-8") as fh:
        annotations: List[Dict[str, Any]] = json.load(fh)

    entries: List[InfoTabSEntry] = []
    skipped = 0

    for ann in annotations:
        table_id: str = ann["table_id"]
        table_file = tables_dir / f"{table_id}.json"

        if not table_file.exists():
            log.warning("Table file missing — skipping annotation: %s", table_file)
            skipped += 1
            continue

        with table_file.open("r", encoding="utf-8") as fh:
            raw_table: Dict[str, Any] = json.load(fh)

        entries.append(
            InfoTabSEntry(
                table_id=table_id,
                hypothesis=ann["hypothesis"],
                label=ann["label"],
                table_df=_table_json_to_dataframe(raw_table),
            )
        )
        if max_examples is not None and len(entries) >= max_examples:
            break

    log.info(
        "Loaded %d entries from '%s' (skipped %d missing tables, max_examples=%s).",
        len(entries),
        annotation_file.name,
        skipped,
        max_examples,
    )
    return entries


# ── DataModule ────────────────────────────────────────────────────────────────

class InfoTabSDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for the InfoTabS NLI benchmark.

    Encapsulates the complete data pipeline: tokenizer caching,
    split loading, and DataLoader construction. Designed to be composed
    with :class:`~src.models.table_classifier.TableNLIClassifier` inside
    a :class:`~pytorch_lightning.Trainer`.

    Args:
        cfg: Hydra :class:`~omegaconf.DictConfig` with sub-configs
            ``cfg.model`` (for the tokenizer name) and ``cfg.data``
            (for paths, batch size, etc.).

    Example:
        >>> dm = InfoTabSDataModule(cfg)
        >>> dm.setup("fit")
        >>> for batch in dm.train_dataloader():
        ...     print(batch["input_ids"].shape)  # (8, 512)
        ...     break
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self._data_cfg = cfg.data
        self._model_name: str = cfg.model.name

        self._tokenizer: Optional[TapasTokenizer] = None
        self._train_ds: Optional[InfoTabSDataset] = None
        self._val_ds: Optional[InfoTabSDataset] = None
        self._test_ds: Optional[InfoTabSDataset] = None

        log.info(
            "InfoTabSDataModule created — model='%s', batch_size=%d.",
            self._model_name,
            self._data_cfg.batch_size,
        )

    # ── Lightning hooks ───────────────────────────────────────────────────────

    def prepare_data(self) -> None:
        """Download and cache the TAPAS tokenizer vocabulary.

        Called once on the main process before :meth:`setup`. Does **not**
        assign any state (Lightning guarantee for distributed training).
        """
        log.info("Caching TAPAS tokenizer: '%s'.", self._model_name)
        TapasTokenizer.from_pretrained(self._model_name)

    def setup(self, stage: Optional[str] = None) -> None:
        """Instantiate datasets for the requested training stage.

        Args:
            stage: One of ``"fit"``, ``"validate"``, ``"test"``,
                ``"predict"``, or ``None`` (all stages).
        """
        tokenizer = TapasTokenizer.from_pretrained(self._model_name)
        processed_dir = Path(self._data_cfg.processed_dir)
        tables_dir = processed_dir / "tables"
        max_length: int = self._data_cfg.max_length
        train_subset_size = self._data_cfg.get("train_subset_size")
        dev_subset_size = self._data_cfg.get("dev_subset_size")

        if stage in ("fit", None):
            self._train_ds = InfoTabSDataset(
                _load_entries(
                    processed_dir / self._data_cfg.train_file,
                    tables_dir,
                    max_examples=train_subset_size,
                ),
                tokenizer,
                max_length,
            )
            self._val_ds = InfoTabSDataset(
                _load_entries(
                    processed_dir / self._data_cfg.dev_file,
                    tables_dir,
                    max_examples=dev_subset_size,
                ),
                tokenizer,
                max_length,
            )

        if stage in ("test", "predict", None):
            self._test_ds = InfoTabSDataset(
                _load_entries(processed_dir / self._data_cfg.test_file, tables_dir),
                tokenizer,
                max_length,
            )

        log.info("DataModule setup complete for stage='%s'.", stage)

    def train_dataloader(self) -> DataLoader:
        """Return a shuffled training DataLoader."""
        assert self._train_ds is not None, "Call setup('fit') first."
        return DataLoader(
            self._train_ds,
            batch_size=self._data_cfg.batch_size,
            shuffle=True,
            num_workers=self._data_cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """Return the validation DataLoader (no shuffle)."""
        assert self._val_ds is not None, "Call setup('fit') first."
        return DataLoader(
            self._val_ds,
            batch_size=self._data_cfg.batch_size,
            shuffle=False,
            num_workers=self._data_cfg.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        """Return the test DataLoader (no shuffle)."""
        assert self._test_ds is not None, "Call setup('test') first."
        return DataLoader(
            self._test_ds,
            batch_size=self._data_cfg.batch_size,
            shuffle=False,
            num_workers=self._data_cfg.num_workers,
            pin_memory=True,
        )
