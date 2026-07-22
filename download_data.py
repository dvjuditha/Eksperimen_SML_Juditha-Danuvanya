import pandas as pd
from sklearn.datasets import load_breast_cancer
import os

print("Downloading Breast Cancer dataset...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

out_dir = "/Users/71234/CBS/digdaya-bi/practioner/Eksperimen_SML_Juditha-Danuvanya_V2/breast_cancer_raw"
os.makedirs(out_dir, exist_ok=True)
df.to_csv(os.path.join(out_dir, "raw_data.csv"), index=False)
print("Data saved to", os.path.join(out_dir, "raw_data.csv"))
