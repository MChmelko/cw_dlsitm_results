import numpy as np
import torch
import torch.nn as nn
import h5py

import optuna

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from torch.utils.data import TensorDataset, DataLoader, Subset

#-------------------------------------------------------------------
#MODEL

class CNN(nn.Module):

        def __init__(self, input_len, cfg):
                super().__init__()

                if cfg["activation"] == "relu":
                        activation = nn.ReLU
                elif cfg["activation"] == "selu":
                        activation = nn.SELU
                else:
                        raise Exception("Unknown activation function")


                if cfg["pool_type"] == "max":
                        pooling = nn.MaxPool1d
                elif cfg["pool_type"] == "avg":
                        pooling = nn.AvgPool1d
                else:
                        raise Exception("Unknown pooling type")

                layers = []
                in_channels = 1

                for out_channels in cfg["out_channels"]:
                        layers.extend([
                                nn.Conv1d(
                                        in_channels,
                                        out_channels,
                                        kernel_size=cfg["kernel"],
                                        padding="same"
                                ),
                                activation(),
                                pooling(
                                        kernel_size=cfg["pool"],
                                        stride=cfg["stride"]
                                )
                        ])
                        in_channels = out_channels

                self.conv_layers = nn.Sequential(*layers)
                self.dropout = nn.Dropout(cfg["dropout"])

                with torch.no_grad():
                        dummy = torch.zeros(1, 1, input_len)
                        n_features = self.conv_layers(dummy).flatten(1).shape[1]

                dense = []
                in_features = n_features

                for units in cfg["dense_units"]:
                        dense.extend([
                                nn.Linear(in_features, units),
                                activation()
                        ])
                        in_features = units

                self.dense = nn.Sequential(
                        *dense,
                        nn.Linear(in_features, 5)
                )

        def forward(self, x):
                x = self.conv_layers(x)
                x = self.dropout(x)
                x = x.flatten(1)
                return self.dense(x)

#-------------------------------------------------------------------
#DEFS

def evaluate(model, loader):
        model.eval()
        predictions, actual = [], []

        with torch.no_grad():
                for xb, yb in loader:
                        xb = xb.to(device)
                        scores = model(xb)

                        predictions.extend(scores.argmax(1).cpu().numpy())
                        actual.extend(yb.numpy())

        #macro --> average between classes
        return f1_score(actual, predictions, average="macro")

def create_optimizer(model, cfg):
        conv_weights = []
        dense_weights = []
        biases = []

        for module in model.modules():
                if isinstance(module, nn.Conv1d):
                        conv_weights.append(module.weight)
                        if module.bias is not None:
                                biases.append(module.bias)
                elif isinstance(module, nn.Linear):
                        dense_weights.append(module.weight)
                        if module.bias is not None:
                                biases.append(module.bias)

        param_groups = [
                {
                        "params": conv_weights,
                        "weight_decay": cfg["conv_reg"]
                },
                {
                        "params": dense_weights,
                        "weight_decay": cfg["dense_reg"]
                },
                {
                        "params": biases,
                        "weight_decay": 0.0
                }
        ]

        if cfg["optimizer"] == "rmsprop":
                optimizer = torch.optim.RMSprop(
                        param_groups,
                        lr=cfg["learning_rate"],
                        # default for keras
                        # alpha=0.9,
                        eps=EPSILON
                )
        elif cfg["optimizer"] == "adam":
                optimizer = torch.optim.Adam(
                        param_groups,
                        lr=cfg["learning_rate"],
                        eps=EPSILON
                )
        else:
                raise Exception("Unknown optimizer")

        return optimizer

#-------------------------------------------------------------------
#CONFIG

#MODEL:
AVG = 32
MASKING = True
SAME_MASK_PAIR = False

#DATASET:
AVG_DATA = 32
MASKING_DATA = True
SAME_MASK_PAIR_DATA = True

BATCH_SIZE = 32
EPOCHS = 100
# 1e-7 is keras default
EPSILON = 1e-8
SEED = 42

device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
)

#-------------------------------------------------------------------
#DATASET

if MASKING_DATA:
        if SAME_MASK_PAIR_DATA:
                DATASET = f"./datasets/masking_same_pair/dataset_{AVG_DATA}_avg.hdf5"
        else:
                DATASET = f"./datasets/masking/dataset_{AVG_DATA}_avg.hdf5"
else:
        DATASET = f"./datasets/no_masking/dataset_{AVG_DATA}_avg.hdf5"
# OUTPUT = f"./results/result_{AVG}_avg"

x, y = [], []

with h5py.File(DATASET, "r") as f:
        for class_id in range(5):
                traces = f[f"class{class_id}"][:].astype(np.float32)

                x.append(traces)
                y.append(np.full(len(traces), class_id))

x = np.concatenate(x)
y = np.concatenate(y).astype(np.int64)

print(f"Dataset shape: {x.shape}")
print(f"Class counts: {np.bincount(y)}")

#60:20:20 split
idx = np.arange(len(y))

train_idx, remaining_idx = train_test_split(
        idx, test_size=0.4, random_state=SEED, stratify=y
)

val_idx, test_idx = train_test_split(
        remaining_idx, test_size=0.5, random_state=SEED, stratify=y[remaining_idx]
)

#pytorch convid input = (N, channels, samples)
#numpy data is: (N, samples) --> unsqueeze
x = torch.from_numpy(x).unsqueeze(1)
y = torch.from_numpy(y)

dataset = TensorDataset(x, y)

print(f"Training dataset size: {len(train_idx)}")
print(f"Validation dataset size: {len(val_idx)}")
print(f"Testing dataset size: {len(test_idx)}")

#-------------------------------------------------------------------
#TRAINING

if MASKING:
        if SAME_MASK_PAIR:
                storage = f"sqlite:///database_{AVG}_avg_masking_same_pair_cnn_paper.db"
                study_name = f"CW_DLSITM_{AVG}_avg_masking_same_pair_cnn_paper"
        else:
                storage = f"sqlite:///database_{AVG}_avg_masking_cnn_paper.db"
                study_name = f"CW_DLSITM_{AVG}_avg_masking_cnn_paper"
else:
        storage = f"sqlite:///database_{AVG}_avg_no_masking_cnn_paper.db"
        study_name = f"CW_DLSITM_{AVG}_avg_no_masking_cnn_paper"

#example
study = optuna.load_study(
    study_name=study_name,
    storage=storage
)

# print(f"Best val_f1: {study.best_value}")
print(f"Model params: {study.best_trial.params}")

best_cfg = study.best_trial.user_attrs["cfg"]
print(f"Model cfg: {study.best_trial.user_attrs["cfg"]}")

best_trial = study.best_trial

cfg = best_cfg

trial_seed = SEED + best_trial.number
g = torch.Generator()
g.manual_seed(trial_seed)
torch.manual_seed(trial_seed)
np.random.seed(trial_seed)

train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=g
)

val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=BATCH_SIZE
)

test_loader = DataLoader(
        Subset(dataset, test_idx),
        batch_size=BATCH_SIZE
)

# create model and optimizer
model = CNN(x.shape[-1], cfg).to(device)

# print(model)
# print(
#         "Parameters:",
#         sum(p.numel() for p in model.parameters())
# )

optimizer = create_optimizer(model, cfg)

criterion = nn.CrossEntropyLoss()

# training
best_f1 = -1

best_model = "./models/testing_model"

for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)

                optimizer.zero_grad()

                scores = model(xb)
                loss = criterion(scores, yb)

                loss.backward()
                optimizer.step()

                running_loss += loss.item()

        val_f1 = evaluate(model, val_loader)

        if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), best_model)

        print(
                f"Epoch: {epoch + 1}/{EPOCHS}, "
                f"Loss: {running_loss / len(train_loader):.3f}, "
                f"Validation F1: {val_f1:.3f}"
        )

print(f"\nBest validation F1: {best_f1}")

#-------------------------------------------------------------------
#TESTING

model.load_state_dict(
        torch.load(best_model)
)

model.eval()
predictions, actual = [], []

with torch.no_grad():
        for xb, yb in test_loader:
                xb = xb.to(device)
                scores = model(xb)

                predictions.extend(scores.argmax(1).cpu().numpy())
                actual.extend(yb.numpy())

print("\nTest results:")
print(classification_report(
        actual,
        predictions,
        labels=[0, 1, 2, 3, 4],
        zero_division=0
))
#macro --> average between classes
test_f1 = f1_score(actual, predictions, average="macro")
print(f"Test F1: {test_f1}")

print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(
        actual, predictions
))

model_name = f"{AVG}_avg"
if MASKING:
        if SAME_MASK_PAIR:
                model_name += "_masking_same_pair"
        else:
                model_name += "_masking"
else:
        model_name += "_no_masking"
model_name += "_cnn_paper"

dataset_name = f"{AVG_DATA}_avg"
if MASKING_DATA:
        if SAME_MASK_PAIR_DATA:
                dataset_name += "_masking_same_pair"
        else:
                dataset_name += "_masking"
else:
        dataset_name += "no_masking"

matrix_path = f"./results/test_model_on_dataset/{model_name}/matrices/{dataset_name}.npz"

np.savez_compressed(
        matrix_path,
        actual=np.array(actual),
        predictions=np.array(predictions)
)
