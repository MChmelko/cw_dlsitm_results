import numpy as np
import torch
import torch.nn as nn
import h5py

import optuna

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report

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

def suggest_cfg(trial):
        cfg = {}

        # conv layers
        groups = trial.suggest_int("groups", 1, 7)

        cfg["out_channels"] = [
                trial.suggest_categorical(
                        f"out_channels_{i}",
                        [4, 8, 10, 12, 14, 16, 18, 20]
                )
                for i in range(groups)
        ]


        # dense layers, 1 is included in the final classification
        dense_layers = trial.suggest_int("dense_layers", 1, 3)

        cfg["dense_units"] = [
                trial.suggest_categorical(
                        f"dense_units_{i}",
                        [64, 128, 256, 512, 1024]
                )
                for i in range(dense_layers)
        ]


        # kernel, pooling, etc.
        cfg["pool"] = trial.suggest_int("pool", 1, 6)

        cfg["pool_type"] = trial.suggest_categorical(
                "pool_type", ["max", "avg"]
        )

        cfg["stride"] = trial.suggest_int("stride", 1, 4)

        cfg["kernel"] = trial.suggest_categorical(
                "kernel", [2, 8, 10, 11, 12, 15]
        )


        # regularization
        cfg["conv_reg_enabled"] = trial.suggest_categorical(
                "conv_reg_enabled", [True, False]
        )

        if cfg["conv_reg_enabled"]:
                cfg["conv_reg"] = trial.suggest_float(
                        "conv_reg", 1e-9, 1e-2, log=True
                )
        else:
                cfg["conv_reg"] = 0.0
        
        cfg["dense_reg_enabled"] = trial.suggest_categorical(
                "dense_reg_enabled", [True, False]
        )

        if cfg["dense_reg_enabled"]:
                cfg["dense_reg"] = trial.suggest_float(
                        "dense_reg", 1e-9, 1e-2, log=True
                )
        else:
                cfg["dense_reg"] = 0.0


        # dropout, optimizer, activation, learning rate
        cfg["dropout"] = trial.suggest_categorical(
                "dropout", [0.2, 0.4, 0.6, 0.8]
        )

        cfg["optimizer"] = trial.suggest_categorical(
                "optimizer", ["adam", "rmsprop"]
        )

        cfg["activation"] = trial.suggest_categorical(
                "activation", ["relu", "selu"]
        )

        cfg["learning_rate"] = trial.suggest_float(
                "learning_rate", 1e-5, 1e-2, log=True
        )

        return cfg

def cfg_to_optuna(cfg):
        optuna = {}

        groups = len(cfg["out_channels"])
        optuna["groups"] = groups
        for i in range(groups):
                optuna[f"out_channels_{i}"] = cfg["out_channels"][i]

        dense_layers = len(cfg["dense_units"])
        optuna["dense_layers"] = dense_layers
        for i in range(dense_layers):
                optuna[f"dense_units_{i}"] = cfg["dense_units"][i]

        optuna["pool"] = cfg["pool"]
        optuna["pool_type"] = cfg["pool_type"]
        optuna["stride"] = cfg["stride"]
        optuna["kernel"] = cfg["kernel"]

        optuna["conv_reg_enabled"] = cfg["conv_reg_enabled"]
        if optuna["conv_reg_enabled"]:
                optuna["conv_reg"] = cfg["conv_reg"]
        else:
                optuna["conv_reg"] = 0.0

        optuna["dense_reg_enabled"] = cfg["dense_reg_enabled"]
        if optuna["dense_reg_enabled"]:
                optuna["dense_reg"] = cfg["dense_reg"]
        else:
                optuna["dense_reg"] = 0.0

        optuna["dropout"] = cfg["dropout"]
        optuna["optimizer"] = cfg["optimizer"]
        optuna["activation"] = cfg["activation"]
        optuna["learning_rate"] = cfg["learning_rate"]

        return optuna

def check_input_len_reduction(input_len, cfg):
        # avoid passing by reference shenanigans
        length = input_len

        groups = len(cfg["out_channels"])
        for i in range(groups):
                # if input_len is less that pooling kernel size, then it will fail
                if length < cfg["pool"]:
                        return False
                # output_len = 1 + (input_len - kernel_size + 2 * padding) // stride_len
                # we are using Conv1d with pooling, pooling doesn't use padding by default
                # ==> 1 + (input_len - kernel_size(pool)) // stride_len
                length = 1 + (length - cfg["pool"]) // cfg["stride"]

        return length > 0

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

def train_model_cfg(trial, cfg):
        #create data loaders, seeded because of reproducibility,
        # source: https://docs.pytorch.org/docs/2.15/notes/randomness.html
        trial_seed = SEED + trial.number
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

                trial.report(val_f1, epoch)

                print(
                        f"Epoch: {epoch + 1}/{EPOCHS}, "
                        f"Loss: {running_loss / len(train_loader):.3f}, "
                        f"Validation F1: {val_f1:.3f}"
                )

                if trial.should_prune():
                        raise optuna.TrialPruned()

                if val_f1 > best_f1:
                        best_f1 = val_f1
                        # torch.save(model.state_dict(), best_model)

        print(f"Best validation F1: {best_f1}")

        return best_f1

def objective(trial):
        cfg = suggest_cfg(trial)

        trial.set_user_attr("cfg", cfg)

        if not check_input_len_reduction(x.shape[-1], cfg):
                raise optuna.TrialPruned("Pooling too aggressive for trace length")

        val_f1 = train_model_cfg(trial, cfg)

        return val_f1
        
#-------------------------------------------------------------------
#CONFIG

AVG = 8
MASKING = True
SAME_MASK_PAIR = True

CONFIGS = {
    0: dict(pool=5, stride=2, kernel=12, dropout=0.6, learning_rate = 0.001,
            optimizer="rmsprop", activation="relu", pool_type="max",
            out_channels=[14, 14, 14, 14, 14],
            dense_units=[512],
            conv_reg_enabled=False, dense_reg_enabled = False,
            conv_reg=0.0, dense_reg=0.0),

#groups=5 threw an error
    2: dict(pool=6, stride=4, kernel=15, dropout=0.2, learning_rate = 0.001,
            optimizer="rmsprop", activation="selu", pool_type="max",
            out_channels=[16, 16, 16],
            dense_units=[1024],
            conv_reg_enabled=False, dense_reg_enabled = False,
            conv_reg=0.0, dense_reg=0.0),

    4: dict(pool=3, stride=2, kernel=15, dropout=0.6, learning_rate = 0.001,
            optimizer="rmsprop", activation="selu", pool_type="max",
            out_channels=[12, 12, 12, 12],
            dense_units=[128, 128, 128],
            conv_reg_enabled=False, dense_reg_enabled = False,
            conv_reg=0.0, dense_reg=0.0),
}

BATCH_SIZE = 32
EPOCHS = 100
# 1e-7 is keras default
EPSILON = 1e-8
SEED = 42

device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {device}")
if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"ROCm: {torch.version.hip}")

#-------------------------------------------------------------------
#DATASET

if MASKING:
        if SAME_MASK_PAIR:
                DATASET = f"./datasets/masking_same_pair/dataset_{AVG}_avg.hdf5"
        else:
                DATASET = f"./datasets/masking/dataset_{AVG}_avg.hdf5"
else:
        DATASET = f"./datasets/no_masking/dataset_{AVG}_avg.hdf5"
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

study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
                seed=SEED,
                n_startup_trials=10
        ),
        pruner=optuna.pruners.MedianPruner(
                n_startup_trials=10,
                n_warmup_steps=10,
                interval_steps=2
        ),
        storage=storage,
        load_if_exists=True
)

# initial_trial = cfg_to_optuna(CONFIGS[AVG])
# study.enqueue_trial(initial_trial)

study.optimize(
        objective,
        n_trials=100,
        n_jobs=1
)

print(f"Best val_f1: {study.best_value}")
print(f"Best params: {study.best_trial.params}")

best_cfg = study.best_trial.user_attrs["cfg"]
print(f"Best cfg: {study.best_trial.user_attrs["cfg"]}")

best_trial = study.best_trial

#-------------------------------------------------------------------
#TESTING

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

if MASKING:
        if SAME_MASK_PAIR:
                best_model = f"./models/model_{AVG}_avg_masking_same_pair_cnn_paper"
        else:
                best_model = f"./models/model_{AVG}_avg_masking_cnn_paper"
else:
        best_model = f"./models/model_{AVG}_avg_no_masking_cnn_paper"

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
