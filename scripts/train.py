"""
Training entry point for ai-table-reasoning.

Wires together the Hydra config, InfoTabSDataModule, TableNLIClassifier,
and PyTorch Lightning Trainer.

Usage
-----
Basic run (reads configs/config.yaml)::

    python scripts/train.py

Override any config key from the CLI::

    python scripts/train.py training.learning_rate=1e-5 data.batch_size=16

Hyperparameter sweep (Hydra multi-run)::

    python scripts/train.py --multirun \\
        training.learning_rate=1e-5,5e-5 \\
        data.batch_size=8,16

Outputs are written to ``outputs/<date>/<time>/`` by default (see Hydra
``run.dir`` in configs/config.yaml).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

# Ensure `src` imports work when running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_modules.infotabs_dm import InfoTabSDataModule
from src.models.table_classifier import TableNLIClassifier

log = logging.getLogger(__name__)


def _build_logger(cfg: DictConfig) -> pl.loggers.Logger:
    """Instantiate a W&B or CSV logger depending on the config flag.

    Args:
        cfg: Full Hydra config.

    Returns:
        A :class:`~pytorch_lightning.loggers.WandbLogger` when
        ``cfg.logging.use_wandb`` is ``True``, otherwise a
        :class:`~pytorch_lightning.loggers.CSVLogger`.
    """
    if cfg.logging.get("use_wandb", False):
        return WandbLogger(
            project=cfg.logging.project,
            name=cfg.logging.experiment_name,
            log_model="all",
        )
    return CSVLogger(save_dir=".", name=cfg.logging.experiment_name)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def train(cfg: DictConfig) -> None:
    """Train the TableNLI model with the given Hydra configuration.

    This function is the sole entry point. Hydra resolves ``cfg`` from
    ``configs/config.yaml`` before calling it.

    Args:
        cfg: Hydra :class:`~omegaconf.DictConfig` merged from the base
            config and any CLI overrides.
    """
    log.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg))

    # Deterministic training for reproducibility
    pl.seed_everything(cfg.training.get("seed", 42), workers=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    datamodule = InfoTabSDataModule(cfg)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = TableNLIClassifier(cfg)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_cb = ModelCheckpoint(
        monitor="val/f1",
        mode="max",
        save_top_k=3,
        filename="tapas-epoch{epoch:02d}-f1{val/f1:.4f}",
        auto_insert_metric_name=False,
        save_last=True,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/f1",
        mode="max",
        patience=cfg.training.get("patience", 4),
        verbose=True,
    )
    lr_monitor_cb = LearningRateMonitor(logging_interval="step")

    # ── Logger ────────────────────────────────────────────────────────────────
    logger = _build_logger(cfg)

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=cfg.training.accelerator,
        precision=cfg.training.precision,
        callbacks=[checkpoint_cb, early_stop_cb, lr_monitor_cb],
        logger=logger,
        deterministic=True,
        log_every_n_steps=20,
    )

    # ── Fit ───────────────────────────────────────────────────────────────────
    log.info("Starting training.")
    trainer.fit(model, datamodule=datamodule)

    # ── Test with best checkpoint ─────────────────────────────────────────────
    log.info(
        "Training complete. Best checkpoint: %s (val/f1=%.4f)",
        checkpoint_cb.best_model_path,
        checkpoint_cb.best_model_score or 0.0,
    )
    trainer.test(model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    train()  # pylint: disable=no-value-for-parameter
