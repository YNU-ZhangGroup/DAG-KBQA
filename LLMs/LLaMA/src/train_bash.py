import os
os.environ["WANDB_DISABLED"] = "true"
from llmtuner import run_exp

# Launches the local LLaMA-Factory training entry point.
def main():
    run_exp()

# Provides the TPU spawn hook expected by the training launcher.
def _mp_fn(index):

    main()

if __name__ == "__main__":
    main()
