"""Launch the fourteen missing repetition runs, keeping the six pilot runs intact."""
from pathlib import Path

from .repetition import main

PLAN = Path("configs/repetition-extension.json")
DIGEST = "d0ac7985fbfc8e6c1405f1145529c0214fd956220aeddc76fd900061774b6bf5"


if __name__ == "__main__":
    main(PLAN, DIGEST)
