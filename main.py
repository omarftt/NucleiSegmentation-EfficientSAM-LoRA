import torch
import argparse

from training.trainer import run_train, run_eval


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["train", "eval"])
    parser.add_argument("--experiment", type=int, default=3, choices=[1, 2, 3])
    args = parser.parse_args()

    if args.mode == "train":
        run_train(device=device)

    elif args.mode == "eval":
        print(f"Running experiment {args.experiment}")
        run_eval(experiment=args.experiment, device=device)


if __name__ == "__main__":
    main()
