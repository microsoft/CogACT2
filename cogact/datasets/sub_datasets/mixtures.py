from typing import Any, Dict, List

from cogact.datasets.sub_datasets.unified_v2.specs import unified_v2_mixture_entries


DATASETS_NAMED_MIXTURES: Dict[str, List[Dict[str, Any]]] = {
    "libero": [
        {
            "dataset_class": "LiberoEpisodicDataset",
            "dataset_folder": "libero",
            "weight": 1.0,
            "metadata_file": "episodes_all.json",
        }
    ],
    "robotwin": [
        {
            "dataset_class": "RobotwinEpisodicDataset",
            "dataset_folder": ".",
            "weight": 1.0,
            "metadata_file": "",
        }
    ],
}

DATASETS_NAMED_MIXTURES.update(unified_v2_mixture_entries())
