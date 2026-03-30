"""
TAPAS-based Tabular NLI Classifier — PyTorch Lightning.

Design note: model head selection
----------------------------------
``AutoModelForTableQuestionAnswering`` loads TAPAS with a *cell-selection +
aggregation* head (TQA task).  For 3-class NLI — which is a sequence-level
classification problem — the correct head is
``TapasForSequenceClassification``, loaded here through
``AutoModelForSequenceClassification``.  The encoder weights are identical;
only the task head differs.  Starting from ``google/tapas-base`` gives a
clean slate; for faster convergence consider
``google/tapas-base-finetuned-tabfact`` as the init checkpoint.

Metrics
-------
    train/loss, train/acc, train/f1   (logged per epoch)
    val/loss,   val/acc,   val/f1     (logged per epoch, used for checkpointing)
    test/acc,   test/f1               (logged after trainer.test())

Optimiser
---------
    AdamW with weight-decay-free bias/LayerNorm parameters (standard NLP
    practice) + linear warm-up LR schedule.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score
from transformers import AutoModelForSequenceClassification
from transformers import get_linear_schedule_with_warmup

log = logging.getLogger(__name__)

# Parameters that should NOT receive weight decay (common NLP fine-tuning practice)
_NO_DECAY: frozenset = frozenset({"bias", "LayerNorm.weight"})


class TableNLIClassifier(pl.LightningModule):
    """LightningModule wrapping TAPAS for 3-class Tabular NLI.

    Loads ``google/tapas-base`` (or any compatible checkpoint) via
    :func:`~transformers.AutoModelForSequenceClassification` and fine-tunes
    the full network end-to-end with AdamW + linear warm-up.

    Args:
        cfg: Hydra :class:`~omegaconf.DictConfig` with sub-configs
            ``cfg.model`` and ``cfg.training``.

    Attributes:
        model: Underlying HuggingFace ``TapasForSequenceClassification``.
        train_metrics: :class:`~torchmetrics.MetricCollection` (train phase).
        val_metrics:   :class:`~torchmetrics.MetricCollection` (val phase).
        test_metrics:  :class:`~torchmetrics.MetricCollection` (test phase).

    Example:
        >>> clf = TableNLIClassifier(cfg)
        >>> batch = {
        ...     "input_ids": torch.zeros(2, 512, dtype=torch.long),
        ...     "attention_mask": torch.ones(2, 512, dtype=torch.long),
        ...     "token_type_ids": torch.zeros(2, 512, 7, dtype=torch.long),
        ...     "labels": torch.tensor([0, 1]),
        ... }
        >>> loss = clf.training_step(batch, 0)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        # Save hparams as plain dict to avoid OmegaConf serialisation issues
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

        self._cfg = cfg
        self._model_cfg = cfg.model
        self._train_cfg = cfg.training
        self.num_labels: int = self._model_cfg.num_labels

        # ── Encoder + classification head ─────────────────────────────────
        log.info(
            "Loading '%s' with %d output labels.",
            self._model_cfg.name,
            self.num_labels,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self._model_cfg.name,
            num_labels=self.num_labels,
            hidden_dropout_prob=self._model_cfg.dropout,
            attention_probs_dropout_prob=self._model_cfg.dropout,
        )

        # ── Loss ──────────────────────────────────────────────────────────
        # CrossEntropyLoss combines LogSoftmax + NLLLoss; stable for fp16.
        self.loss_fn: nn.Module = nn.CrossEntropyLoss()

        # ── Metrics ───────────────────────────────────────────────────────
        _metric_kwargs: Dict[str, Any] = {
            "num_classes": self.num_labels,
            "average": "macro",   # macro-F1 is standard for InfoTabS
        }
        _base_metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(**_metric_kwargs),
                "f1": MulticlassF1Score(**_metric_kwargs),
            }
        )
        self.train_metrics = _base_metrics.clone(prefix="train/")
        self.val_metrics = _base_metrics.clone(prefix="val/")
        self.test_metrics = _base_metrics.clone(prefix="test/")

        log.info("TableNLIClassifier ready.")

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run a forward pass through TAPAS.

        Args:
            input_ids: Token IDs, shape ``(batch, seq_len)``.
            attention_mask: Padding mask, shape ``(batch, seq_len)``.
            token_type_ids: TAPAS 7-dim segment IDs,
                shape ``(batch, seq_len, 7)``.
            labels: Optional ground-truth class IDs, shape ``(batch,)``.
                When provided, the model computes the loss internally.

        Returns:
            Dict with keys:

            ``"logits"``
                ``(batch, num_labels)`` — always present.
            ``"loss"``
                Scalar — present only when ``labels`` is not ``None``.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
        result: Dict[str, torch.Tensor] = {"logits": outputs.logits}
        if outputs.loss is not None:
            result["loss"] = outputs.loss
        return result

    # ── Shared step logic ─────────────────────────────────────────────────────

    def _shared_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack a DataLoader batch and run a forward pass.

        Args:
            batch: Collated batch dict with keys ``input_ids``,
                ``attention_mask``, ``token_type_ids``, ``labels``.

        Returns:
            3-tuple of ``(loss, logits, labels)`` all as ``torch.Tensor``.
        """
        output = self.forward(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
            labels=batch["labels"],
        )
        return output["loss"], output["logits"], batch["labels"]

    # ── Lightning training hooks ──────────────────────────────────────────────

    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> torch.Tensor:
        """Execute one training step.

        Args:
            batch: Collated batch from the train DataLoader.
            batch_idx: Index of the current batch (unused here).

        Returns:
            Scalar loss tensor — passed to the optimiser by Lightning.
        """
        loss, logits, labels = self._shared_step(batch)
        preds = logits.argmax(dim=-1)
        self.train_metrics.update(preds, labels)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True)
        return loss

    def validation_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        """Execute one validation step.

        Args:
            batch: Collated batch from the val DataLoader.
            batch_idx: Index of the current batch (unused here).
        """
        loss, logits, labels = self._shared_step(batch)
        preds = logits.argmax(dim=-1)
        self.val_metrics.update(preds, labels)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log_dict(self.val_metrics, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(
        self,
        batch: Dict[str, torch.Tensor],
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        """Execute one test step.

        Args:
            batch: Collated batch from the test DataLoader.
            batch_idx: Index of the current batch (unused here).
        """
        _, logits, labels = self._shared_step(batch)
        preds = logits.argmax(dim=-1)
        self.test_metrics.update(preds, labels)
        self.log_dict(self.test_metrics, on_step=False, on_epoch=True)

    # ── Optimiser & scheduler ─────────────────────────────────────────────────

    def configure_optimizers(self) -> Dict[str, Any]:
        """Set up AdamW with layer-wise weight decay + linear LR warm-up.

        Parameters in ``bias`` and ``LayerNorm.weight`` are excluded from
        weight decay, following standard transformer fine-tuning practice.

        Returns:
            A Lightning-compatible dict with ``"optimizer"`` and
            ``"lr_scheduler"`` entries.
        """
        # Split params into decay / no-decay groups
        param_groups: List[Dict[str, Any]] = [
            {
                "params": [
                    p
                    for name, p in self.model.named_parameters()
                    if not any(nd in name for nd in _NO_DECAY)
                ],
                "weight_decay": self._train_cfg.weight_decay,
            },
            {
                "params": [
                    p
                    for name, p in self.model.named_parameters()
                    if any(nd in name for nd in _NO_DECAY)
                ],
                "weight_decay": 0.0,
            },
        ]

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self._train_cfg.learning_rate,
        )

        # ``estimated_stepping_batches`` accounts for gradient accumulation
        # and the actual number of training steps — available after Trainer.fit()
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self._train_cfg.warmup_steps,
            num_training_steps=self.trainer.estimated_stepping_batches,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
                "name": "learning_rate",
            },
        }
