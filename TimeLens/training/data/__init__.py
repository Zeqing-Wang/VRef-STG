"""Training datasets with lazy imports for lightweight reward/tooling use."""

__all__ = [
    "HybridDataCollator",
    "HybridDataset",
    "GroundingDatasetInference",
    "collate_fn",
    "VRefSTGDataset",
    "VRefSTGInferenceDataset",
]


def __getattr__(name):
    if name == "HybridDataCollator":
        from training.data.collator import HybridDataCollator

        return HybridDataCollator
    if name == "HybridDataset":
        from training.data.hybrid import HybridDataset

        return HybridDataset
    if name in {"GroundingDatasetInference", "collate_fn"}:
        from training.data.inference_collator import GroundingDatasetInference, collate_fn

        return {
            "GroundingDatasetInference": GroundingDatasetInference,
            "collate_fn": collate_fn,
        }[name]
    if name in {"VRefSTGDataset", "VRefSTGInferenceDataset"}:
        from training.data.vref import VRefSTGDataset, VRefSTGInferenceDataset

        return {
            "VRefSTGDataset": VRefSTGDataset,
            "VRefSTGInferenceDataset": VRefSTGInferenceDataset,
        }[name]
    raise AttributeError(name)
