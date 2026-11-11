from pathlib import Path
import hydra
from hydra.core.hydra_config import HydraConfig

from train import train



@hydra.main(config_path="configs", config_name="train", version_base=None)
def main(cfg):
    train(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()