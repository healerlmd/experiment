#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets.custom.custom_dataset import CustomDataset
from pcdet.utils import common_utils


def main():
    parser = argparse.ArgumentParser(description='Create the OSDaR23 training GT sampling database.')
    parser.add_argument(
        '--data-root', type=Path,
        default=Path(__file__).resolve().parents[3] / 'datasets' / 'osdar23' / 'voxelnext_format'
    )
    args = parser.parse_args()

    cfg_path = REPO_ROOT / 'tools' / 'cfgs' / 'osdar23_models' / 'voxelnext.yaml'
    cfg_from_yaml_file(str(cfg_path), cfg)
    data_root = args.data_root.resolve()
    train_info = data_root / cfg.DATA_CONFIG.INFO_PATH['train'][0]
    if not train_info.is_file():
        parser.error(f'training info file not found: {train_info}')

    dataset = CustomDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=data_root,
        logger=common_utils.create_logger(),
    )
    dataset.create_groundtruth_database(
        info_path=str(train_info), used_classes=cfg.CLASS_NAMES, split='train'
    )


if __name__ == '__main__':
    main()
