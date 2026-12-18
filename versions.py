import torch
import numpy
import h5py
import sklearn
import matplotlib
import optuna
import seaborn

print("PyTorch:", torch.__version__)
print("HIP:", torch.version.hip)
print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("NumPy:", numpy.__version__)
print("h5py:", h5py.__version__)
print("scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Optuna:", optuna.__version__)
print("Seaborn:", seaborn.__version__)
