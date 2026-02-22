"""
dataset.py — Shared ECG-FM dataset, transforms, schema, and collate logic.

Used by both predict.py and saliency.py to avoid duplication.
"""

from __future__ import annotations

import sys
from itertools import chain
from typing import List

import torch
from torch.utils.data import DataLoader, Dataset
from scipy.io import loadmat

from config.paths import FAIRSEQ_SIGNALS_DIR
from config.settings import (
    SAMPLE_RATE, N_SAMPLES, ECG_FM_LEAD_ORDER, BATCH_SIZE, NUM_WORKERS,
)

if FAIRSEQ_SIGNALS_DIR.exists() and str(FAIRSEQ_SIGNALS_DIR) not in sys.path:
    sys.path.insert(0, str(FAIRSEQ_SIGNALS_DIR))


def build_transforms():
    """Standard ECG-FM preprocessing transform chain."""
    from ecg_transform.t.common import HandleConstantLeads, LinearResample, ReorderLeads
    from ecg_transform.t.cut import SegmentNonoverlapping
    from ecg_transform.t.scale import Standardize
    return [
        ReorderLeads(expected_order=ECG_FM_LEAD_ORDER, missing_lead_strategy="raise"),
        LinearResample(desired_sample_rate=SAMPLE_RATE),
        HandleConstantLeads(strategy="zero"),
        Standardize(),
        SegmentNonoverlapping(segment_length=N_SAMPLES),
    ]


def build_schema():
    """Standard ECG-FM input schema."""
    from ecg_transform.inp import ECGInputSchema
    return ECGInputSchema(
        sample_rate=SAMPLE_RATE,
        expected_lead_order=ECG_FM_LEAD_ORDER,
        required_num_samples=N_SAMPLES,
    )


class ECGFMDataset(Dataset):
    """ECG-FM .mat dataset — loads, transforms, and segments."""

    def __init__(self, file_paths, schema=None, transforms=None):
        self.file_paths = file_paths
        self.schema = schema or build_schema()
        self.transforms = transforms or build_transforms()

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        from ecg_transform.inp import ECGInput
        from ecg_transform.sample import ECGMetadata, ECGSample

        mat = loadmat(self.file_paths[idx])
        meta = ECGMetadata(
            sample_rate=int(mat["org_sample_rate"][0, 0]),
            num_samples=mat["feats"].shape[1],
            lead_names=ECG_FM_LEAD_ORDER,
            unit=None, input_start=0, input_end=mat["feats"].shape[1],
        )
        meta.file = self.file_paths[idx]
        inp = ECGInput(mat["feats"], meta)
        sample = ECGSample(inp, self.schema, self.transforms)
        return torch.from_numpy(sample.out).float(), inp


def collate_fn(inps):
    """Batch collate: concatenate sources and replicate metadata per segment."""
    ids = list(chain.from_iterable([[inp[1]] * inp[0].shape[0] for inp in inps]))
    return torch.cat([inp[0] for inp in inps]), ids


def build_loader(file_paths: List[str]) -> DataLoader:
    """Build a DataLoader for the given .mat file paths."""
    ds = ECGFMDataset(file_paths)
    return DataLoader(
        ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        pin_memory=False, shuffle=False, collate_fn=collate_fn, drop_last=False,
    )
