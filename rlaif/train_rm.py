import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from reward_model import RewardModel, step_inputs


class RewardDataset(Dataset):
    def __init__(self, path):
        first, second = [], [] #first traj and second traj
        pair_index = {} # traj pair index
        rows, labels = [], [] # preference labels
        env_ids = set()
        with path.open() as file:
            for line_number, line in enumerate(file):
                row = json.loads(line)
                env_ids.add(row["env_id"])
                pair_id = row.get("pair_id", ("line", line_number))
                if pair_id not in pair_index:
                    pair_index[pair_id] = len(first)
                    for name, traj_list in (("traj1", first), ("traj2", second)):
                        traj = row[name]
                        traj_list.append(step_inputs(traj["observations"][1:], traj["actions"]))
                for label in row.get("votes", [row["preference"]]):
                    rows.append(pair_index[pair_id])
                    labels.append(0.5 if label in ("equal", "tie") else label)
        self.env_id = env_ids.pop()
        self.first = torch.stack(first)
        self.second = torch.stack(second)
        self.pair_ids = torch.tensor(rows)
        self.preferences = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.preferences)

    def __getitem__(self, index):
        pair = self.pair_ids[index]
        return self.first[pair], self.second[pair], self.preferences[index]


def bradley_terry_loss(model, traj1, traj2, preference):
    # Compute loss
    score1 = model(traj1).sum(dim=1)
    score2 = model(traj2).sum(dim=1)
    loss1 = -F.logsigmoid(score1 - score2)
    loss2 = -F.logsigmoid(score2 - score1)
    return (preference * loss1 + (1 - preference) * loss2).mean()


def train(model, data_loader, optimizer, device):
    # Train the reward model for one epoch
    model.train()
    total = 0.0
    for traj1, traj2, preference in data_loader:
        loss = bradley_terry_loss(model, traj1.to(device), traj2.to(device), preference.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(preference)
    return total / len(data_loader.dataset)


@torch.no_grad()
def evaluate(model, data_loader, device):
    # Evaluate the reward model on the validation set
    model.eval()
    total = 0.0
    for traj1, traj2, preference in data_loader:
        loss = bradley_terry_loss(model, traj1.to(device), traj2.to(device), preference.to(device))
        total += loss.item() * len(preference)
    return total / len(data_loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preference_path", type=Path, required=True)
    parser.add_argument("--reward_model_path", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Use a positive number of epochs and a positive batch size.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    dataset = RewardDataset(args.preference_path)
    pairs = torch.randperm(len(dataset.first))
    n_valid = len(pairs) // 10
    valid_pairs, train_pairs = pairs[:n_valid], pairs[n_valid:]
    valid_mask = torch.isin(dataset.pair_ids, valid_pairs)
    train_set = Subset(dataset, torch.where(~valid_mask)[0].tolist())
    valid_set = Subset(dataset, torch.where(valid_mask)[0].tolist())
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, generator=torch.Generator())

    input_dim = dataset.first.shape[-1]
    model = RewardModel(input_dim)
    steps = torch.cat((dataset.first[train_pairs], dataset.second[train_pairs])).reshape(-1, input_dim)
    model.mean.copy_(steps.mean(0))
    model.std.copy_(steps.std(0, unbiased=False).clamp_min(1e-4))
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        train_loss = train(model, train_loader, optimizer, args.device)
        val_text = "N/A"
        if n_valid:
            val_loss = evaluate(model, valid_loader, args.device)
            val_text = f"{val_loss:.4f}"
        print(f"Epoch {epoch + 1}/{args.epochs}  train_loss={train_loss:.4f}  val_loss={val_text}", flush=True)

    args.reward_model_path.parent.mkdir(parents=True, exist_ok=True)
    with args.reward_model_path.open("xb") as file:
        torch.save({"env_id": dataset.env_id, "input_dim": input_dim, "weights": model.cpu().state_dict()}, file)
    print(f"Saved reward model to {args.reward_model_path}")


if __name__ == "__main__":
    main()
