import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def main():
    print("Mulai proses Automasi Preprocessing Breast Cancer Dataset...")
    
    # 1. Load Data
    raw_path = os.path.join("..", "breast_cancer_raw", "raw_data.csv")
    df = pd.read_csv(raw_path)
    print(f"Data raw berhasil diload dengan ukuran: {df.shape}")
    
    # 2. Pisahkan fitur (X) dan target (y)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 3. Train-Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Ukuran X_train: {X_train.shape}, X_test: {X_test.shape}")
    
    # 4. Scaling (StandardScaler) karena semua fitur bersifat numerik
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # 5. Simpan Hasil ke folder breast_cancer_preprocessing
    # Kita simpan di folder Kriteria 1 dan copy juga ke folder Kriteria 2 (SMSML_V2)
    output_dir_kriteria_1 = os.path.join("..", "breast_cancer_preprocessing")
    output_dir_kriteria_2 = "/Users/71234/CBS/digdaya-bi/practioner/SMSML_Juditha-Danuvanya_V2/breast_cancer_preprocessing"
    
    for out_dir in [output_dir_kriteria_1, output_dir_kriteria_2]:
        os.makedirs(out_dir, exist_ok=True)
        X_train_scaled.to_csv(os.path.join(out_dir, "X_train.csv"), index=False)
        X_test_scaled.to_csv(os.path.join(out_dir, "X_test.csv"), index=False)
        y_train.to_csv(os.path.join(out_dir, "y_train.csv"), index=False)
        y_test.to_csv(os.path.join(out_dir, "y_test.csv"), index=False)
        print(f"Hasil preprocessing disimpan di: {out_dir}")
        
    print("Automasi preprocessing SELESAI!")

if __name__ == "__main__":
    main()
