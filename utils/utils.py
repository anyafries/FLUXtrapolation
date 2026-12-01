"""Utility functions for the FLUXNET benchmark."""

import logging
import os
from functools import lru_cache

import numpy as np
import pandas as pd

RESULTS_DIR = 'results'

def setup_logging(name=None):
    """
    Set up logging configuration and return a logger.

    Args:
        name: Logger name (typically __name__ from the calling module).
            If None, returns the root logger.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )
    return logging.getLogger(name)


logger = setup_logging(__name__)


# ----------- Path helper functions -----------

def get_exp_name(setting, target, model_name, val_strategy):
    """Build canonical experiment name."""
    return f"{setting}_{target}_{model_name}_val_{val_strategy}"


def get_predictions_path(setting, target, model_name, val_strategy):
    """Get path for predictions file."""
    exp_name = get_exp_name(setting, target, model_name, val_strategy)
    return os.path.join(RESULTS_DIR, 'models', f"{exp_name}_predictions.csv")


def get_metrics_path(setting, target, model_name, val_strategy):
    """Get path for metrics file."""
    exp_name = get_exp_name(setting, target, model_name, val_strategy)
    return os.path.join(RESULTS_DIR, 'metrics', f"{exp_name}.csv")


def get_params_path(setting, target, model_name, val_strategy):
    """Get path for best parameters file."""
    exp_name = get_exp_name(setting, target, model_name, val_strategy)
    return os.path.join(RESULTS_DIR, 'models', f"{exp_name}_best_params.json")


def get_model_path(setting, target, model_name, val_strategy):
    """Get path for a saved (fitted) model checkpoint."""
    exp_name = get_exp_name(setting, target, model_name, val_strategy)
    return os.path.join(RESULTS_DIR, 'models', f"{exp_name}_model.pt")


# ----------- Generic I/O functions -----------

def save_csv(df, path):
    """Generic CSV save with directory creation and logging."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Saved: {path}")


def load_csv(path):
    """Generic CSV load with logging. Returns None if file doesn't exist."""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    logger.info(f"Loaded: {path} ({len(df)} rows)")
    return df


# ----------- QC mask for predictions -----------

@lru_cache(maxsize=None)
def _load_site_qc_mask(site_id, data_path):
    """Hourly qc_mask of one site as a boolean Series indexed by time."""
    site = pd.read_csv(os.path.join(data_path, 'sites', f"{site_id}.csv"),
                       usecols=['time', 'qc_mask'])
    return pd.Series(site['qc_mask'].astype(bool).values,
                     index=pd.to_datetime(site['time']))


def attach_qc_mask(df, data_path='data'):
    """
    Add the hourly `qc_mask` column (True = quality-controlled measurement) to
    a predictions DataFrame, matched on site_id + time from
    `<data_path>/sites/<site_id>.csv`. Returns df unchanged if it already has
    the column. Raises FileNotFoundError if a site file is missing and
    ValueError if a prediction row has no matching timestamp.
    """
    if 'qc_mask' in df.columns:
        return df

    data_path = os.path.abspath(data_path)
    times = pd.to_datetime(df['time']).to_numpy()
    qc_mask = np.zeros(len(df), dtype=bool)
    for site_id, rows in df.groupby('site_id', sort=False).indices.items():
        matched = _load_site_qc_mask(site_id, data_path).reindex(times[rows])
        if matched.isna().any():
            raise ValueError(
                f"{int(matched.isna().sum())} prediction rows of site {site_id} "
                f"have no matching timestamp in the site file")
        qc_mask[rows] = matched.to_numpy(dtype=bool)

    df = df.copy()
    df['qc_mask'] = qc_mask
    return df


# ----------- Experiment discovery -----------

def find_available_experiments(results_dir=RESULTS_DIR):
    """
    Find all available prediction files.

    Returns:
        list of tuples: (setting, target, model_name)
    """
    results_dir = os.path.join(results_dir, 'models')
    if not os.path.exists(results_dir):
        logger.warning(f"Results directory not found: {results_dir}")
        return []

    experiments = []
    for filename in os.listdir(results_dir):
        print(f"Checking file: {filename}")
        if filename.endswith('_predictions.csv'):
            # Parse filename: {setting}_{target}_{model}_val_{strategy}_predictions.csv
            base = filename.replace('_predictions.csv', '')
            for strategy in ['mean', 'max', 'discrepancy']:
                if base.endswith(f'_val_{strategy}'):
                    base = base[:-len(f'_val_{strategy}')]
                    setting, target, model_name = base.rsplit('_', 2)
                    experiments.append((setting, target, model_name, strategy))
                    break
    return experiments

