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

class ResidualBlock1d(nn.Module):
        def __init__(
                self,
                in_channels,
                out_channels,
                kernel_size=11,
                block_type="inception_pooling",
                pooling=True
        ):
                super().__init__()

                if kernel_size % 2 == 0:
                        raise ValueError("kernel_size must be odd to preserve input length")

                if block_type == "inception_pooling":
                        first_kernel = 1

                elif block_type == "two_layer_pooling":
                        first_kernel = kernel_size

                else:
                        raise ValueError("Unknown block type")

                self.conv1 = nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size=first_kernel,
                        stride=1,
                        # when preserving input length and kernel_size is odd,
                        # then padding is kernel_size/2, integer division to make sure
                        padding=first_kernel // 2
                )

                self.act1 = nn.SELU()

                self.conv2 = nn.Conv1d(
                        out_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        # when preserving input length and kernel_size is odd,
                        # then padding is kernel_size/2, integer division to make sure
                        padding=kernel_size // 2
                )

                if in_channels == out_channels:
                        self.shortcut = nn.Identity()
                else:
                        self.shortcut = nn.Conv1d(
                                in_channels,
                                out_channels,
                                kernel_size=1,
                                stride=1
                        )

                self.act2 = nn.SELU()

                if pooling:
                        self.pool = nn.AvgPool1d(
                                kernel_size=2,
                                stride=2
                        )
                else:
                        self.pool = nn.Identity()

        def forward(self, x):
                residual = self.shortcut(x)

                out = self.conv1(x)
                out = self.act1(out)
                out = self.conv2(out)

                out = out + residual
                out = self.act2(out)
                out = self.pool(out)

                return out

class ResNet1d(nn.Module):
        def __init__(
                self,
                input_len=900,
                num_classes=5,
                kernel_size=11,
                num_blocks=None,
                block_type="inception_pooling",
                dense_units=10,
                width_multiplier=1,
                dropout=0
        ):
                super().__init__()

                if num_blocks == None:
                        num_blocks = max(1, int(np.floor(np.log2(input_len)) - 2))

                self.input_len = input_len
                self.num_blocks = num_blocks

                channels = [
                        min(width_multiplier * (2**i), 256)
                        for i in range(num_blocks)
                ]
                
                layers = []
                in_channels = 1
                i = 1

                for out_channels in channels:
                        pooling = (i != num_blocks)

                        layers.append(
                                ResidualBlock1d(
                                        in_channels=in_channels,
                                        out_channels=out_channels,
                                        kernel_size=kernel_size,
                                        block_type=block_type,
                                        pooling=pooling
                                )
                        )

                        in_channels = out_channels
                        i += 1

                self.residual_layers = nn.Sequential(*layers)

                self.global_pool = nn.AdaptiveAvgPool1d(1)

                if dropout > 0:
                        dropout_layer = nn.AlphaDropout(dropout)
                else:
                        dropout_layer = nn.Identity()

                self.classifier = nn.Sequential(
                        nn.Flatten(),

                        nn.Linear(in_channels, dense_units),
                        nn.SELU(),

                        dropout_layer,

                        nn.Linear(dense_units, dense_units),
                        nn.SELU(),

                        nn.Linear(dense_units, num_classes)
                )

                # Keras default init is Glorot uniform
                # worth testing different inits
                # LeCun normal should be good with SELU
                self.apply(self.lecun_init)

        @staticmethod
        def glorot_init(module):
                if isinstance(module, (nn.Conv1d, nn.Linear)):
                        nn.init.xavier_uniform_(module.weight)

                        if module.bias is not None:
                                nn.init.zeros_(module.bias)

        @staticmethod
        def lecun_init(module):
                if isinstance(module, (nn.Conv1d, nn.Linear)):
                        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)

                        nn.init.normal_(
                                module.weight,
                                mean=0.0,
                                std=1.0 / np.sqrt(fan_in)
                        )

                        if module.bias is not None:
                                nn.init.zeros_(module.bias)

        def forward(self, x):
                if x.ndim != 3 or x.shape[1] != 1:
                        raise ValueError("Expected input shape: (batch_size, 1, length)")

                if x.shape[-1] != self.input_len:
                        raise ValueError(
                                f"Expected trace length: {self.input_len},"
                                f"got {x.shape[-1]}"
                        )

                x = self.residual_layers(x)
                x = self.global_pool(x)
                x = self.classifier(x)

                return x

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

# TODO: create_optimizer function that creates an optimizer with weight_decay not applied to biases
def create_optimizer(model, learning_rate, weight_decay):
        decay = []
        no_decay = []

        for module in model.modules():
                if isinstance(module, (nn.Conv1d, nn.Linear)):
                        decay.append(module.weight)
                        if module.bias is not None:
                                no_decay.append(module.bias)

        param_groups = [
                {
                        "params": decay,
                        "weight_decay": weight_decay
                },
                {
                        "params": no_decay,
                        "weight_decay": 0.0
                }
        ]

        optimizer = torch.optim.AdamW(
                param_groups,
                lr=learning_rate
        )

        return optimizer

def objective(trial):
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
        dropout = trial.suggest_categorical(
                "dropout",
                [0.1, 0.2, 0.3, 0.5]
        )

        width_multiplier = trial.suggest_int(
                "width_multiplier",
                1, 2
        )

        block_type = trial.suggest_categorical(
                "block_type",
                ["two_layer_pooling", "inception_pooling"]
        )

        kernel_size = trial.suggest_categorical(
                "kernel_size",
                [3, 5, 9, 11]
        )

        model = ResNet1d(
                input_len=900,
                num_classes=5,
                kernel_size=kernel_size,
                block_type=block_type,
                dense_units=10,
                width_multiplier=width_multiplier,
                dropout=dropout
        ).to(device)

        # print(model)
        # print(
        #         "Parameters:",
        #         sum(p.numel() for p in model.parameters())
        # )

        learning_rate = trial.suggest_float(
                "learning_rate",
                1e-5,
                1e-3,
                log=True
        )

        weight_decay = trial.suggest_float(
                "weight_decay",
                1e-6,
                1e-3,
                log=True
        )

        # optimizer = torch.optim.AdamW(
        #         model.parameters(),
        #         lr=learning_rate,
        #         weight_decay=weight_decay
        # )

        optimizer = create_optimizer(
                model,
                learning_rate,
                weight_decay
        )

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

#-------------------------------------------------------------------
#CONFIG

AVG = 8
MASKING = True
SAME_MASK_PAIR = True
BATCH_SIZE = 32
EPOCHS = 100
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
                storage = f"sqlite:///database_{AVG}_avg_masking_same_pair_resnet.db"
                study_name = f"CW_DLSITM_{AVG}_avg_masking_same_pair_resnet"
        else:
                storage = f"sqlite:///database_{AVG}_avg_masking_resnet.db"
                study_name = f"CW_DLSITM_{AVG}_avg_masking_resnet"
else:
        storage = f"sqlite:///database_{AVG}_avg_no_masking_resnet.db"
        study_name = f"CW_DLSITM_{AVG}_avg_no_masking_resnet"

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

study.optimize(
        objective,
        n_trials=100,
        n_jobs=1
)

print(f"Best val_f1: {study.best_value}")
print(f"Best params: {study.best_trial.params}")

best_trial = study.best_trial

#-------------------------------------------------------------------
#TESTING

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
model = ResNet1d(
        input_len=900,
        num_classes=5,
        kernel_size=best_trial.params["kernel_size"],
        block_type=best_trial.params["block_type"],
        dense_units=10,
        width_multiplier=best_trial.params["width_multiplier"],
        dropout=best_trial.params["dropout"]
).to(device)

# print(model)
# print(
#         "Parameters:",
#         sum(p.numel() for p in model.parameters())
# )

# optimizer = torch.optim.AdamW(
#         model.parameters(),
#         lr=best_trial.params["learning_rate"],
#         weight_decay=best_trial.params["weight_decay"]
# )

optimizer = create_optimizer(
        model,
        best_trial.params["learning_rate"],
        best_trial.params["weight_decay"]
)

criterion = nn.CrossEntropyLoss()

# training
best_f1 = -1

if MASKING:
        if SAME_MASK_PAIR:
                best_model = f"./models/model_{AVG}_avg_masking_same_pair_resnet"
        else:
                best_model = f"./models/model_{AVG}_avg_masking_resnet"
else:
        best_model = f"./models/model_{AVG}_avg_no_masking_resnet"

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
