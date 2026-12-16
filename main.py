### main.py: entry point for training and evaluation (Hydra, configs/train.yaml) ###

import os
import hydra

from pathlib import Path
from hydra.core.hydra_config import HydraConfig

from train import train
from evaluate import evaluate



@hydra.main(config_path="configs", config_name="train", version_base=None)
def main(cfg):
    if cfg.carbon_tracking.enabled:
        from codecarbon import EmissionsTracker

        os.makedirs(cfg.carbon_tracking.output_dir, exist_ok = True)
        tracker = EmissionsTracker(
            project_name = cfg.carbon_tracking.project_name,
            output_dir = cfg.carbon_tracking.output_dir,
            output_file = cfg.carbon_tracking.output_file,
            experiment_id = cfg.carbon_tracking.experiment_id,
            log_level = "error",
        )

        tracker.start()
    
    out = Path(HydraConfig.get().runtime.output_dir)
    if cfg.mode == "train":
        train(cfg, out)
    elif cfg.mode == "eval":
        evaluate(cfg, out)
    else:
        raise ValueError(f"Unknown mode {cfg.mode}")

    if cfg.carbon_tracking.enabled:
        emissions: float = tracker.stop()
        print(f"Estimated CO2 emissions: {emissions:.3f} kg")


if __name__ == "__main__":
    main()