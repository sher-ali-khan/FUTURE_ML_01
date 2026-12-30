import sys
import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
import sklearn

assert sys.version.startswith("3.11.3"), f"Expected Python 3.11.3, got {sys.version}"

print("Python version :", sys.version.split()[0])
print("Executable     :", sys.executable)
print("NumPy          :", np.__version__)
print("Pandas         :", pd.__version__)
print("Matplotlib     :", matplotlib.__version__)
print("Seaborn        :", sns.__version__)
print("Scikit-learn   :", sklearn.__version__)

df = pd.DataFrame({"day": [1, 2, 3, 4], "sales": np.array([100, 120, 115, 140])})
print("Mean sales     :", df["sales"].mean())