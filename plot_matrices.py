import numpy as np
import matplotlib.pyplot as plt
import seaborn
from sklearn.metrics import confusion_matrix

ARCHITECTURE = "cnn_paper"
AVG = 32
MASKING = True
SAME_MASK_PAIR = False

AVGS_DATA = [0, 2, 4, 8, 16, 32]
MASKING_DATA = True
SAME_MASK_PAIR_DATA = True

CLASSES = [i for i in range(5)]

ncols = 2
nrows = 3

fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4*ncols, 3*nrows)
)

axes = np.array(axes).reshape(-1)

for i, AVG_DATA in enumerate(AVGS_DATA):
        model_name = f"{AVG}_avg"
        if MASKING:
                if SAME_MASK_PAIR:
                        model_name += "_masking_same_pair"
                else:
                        model_name += "_masking"
        else:
                model_name += "_no_masking"
        model_name += f"_{ARCHITECTURE}"

        dataset_name = f"{AVG_DATA}_avg"
        if MASKING_DATA:
                if SAME_MASK_PAIR_DATA:
                        dataset_name += "_masking_same_pair"
                else:
                        dataset_name += "_masking"
        else:
                dataset_name += "_no_masking"

        matrix_path = f"./results/test_model_on_dataset/{model_name}/matrices/{dataset_name}.npz"
        
        data = np.load(matrix_path)

        actual = data["actual"]
        predictions = data["predictions"]

        cm = confusion_matrix(
                actual,
                predictions
        )

        seaborn.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                square=True,
                xticklabels=CLASSES,
                yticklabels=CLASSES,
                cbar=True,
                ax=axes[i]
        )

        axes[i].set_title(f"{AVG_DATA} averaging dataset", fontsize=11)
        axes[i].set_xlabel("Predicted label")
        axes[i].set_ylabel("True label")

plt.tight_layout()

if MASKING_DATA:
        if SAME_MASK_PAIR_DATA:
                matrices_group = "masking_same_pair"
        else:
                matrices_group = "masking"
else:
        matrices_group = "no_masking"

figure_path = f"./results/test_model_on_dataset/{model_name}/matrices/matrices_{matrices_group}.pdf"
plt.savefig(
        figure_path,
        bbox_inches="tight"
)

plt.show()
