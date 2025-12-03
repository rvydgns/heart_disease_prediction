import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

import matplotlib.pyplot as plt
import seaborn as sns

# Yeni veri setine göre kategorik sütunlar ve dosya adı
CATEGORICAL_COLS = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
FILE_PATH = 'heart.csv'


def load_data(file_path: str):
    try:
        df = pd.read_csv(file_path)
        print("Veri seti başarıyla yüklendi.")
        print(f"Başlangıç satır sayısı: {len(df)}")
        return df
    except FileNotFoundError:
        print(f"Hata: '{file_path}' bulunamadı.")
        return None


def check_perfect_correlation(df: pd.DataFrame):
    target_col = 'HeartDisease' if 'HeartDisease' in df.columns else 'target'
    corr = df.corr(numeric_only=True)
    target_corr = corr[target_col].abs().sort_values(ascending=False)

    print("\n## Korelasyon Kontrolü (Hedef ile ilişki)")
    print(target_corr.head(10))


def preprocess_data(df: pd.DataFrame):
    rows = len(df)
    print(f"Başlangıç satır sayısı: {rows}")

    # Mantıksız sıfır değerlerinin temizliği
    df = df[df['RestingBP'] != 0]
    df = df[df['Cholesterol'] != 0]
    df = df[df['MaxHR'] != 0]

    final_rows = len(df)
    print(f"0 değerleri temizlendikten sonra satır sayısı: {final_rows}")

    # Hedef ve özellik ayırma
    X = df.drop('HeartDisease', axis=1)
    y = df['HeartDisease']

    # Kategorik değişkenlerin one-hot encoding ile dönüştürülmesi
    X = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True)
    print(f"One-hot encoding sonrası feature sayısı: {X.shape[1]}")

    # Train / Test bölme
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print(f"Eğitim seti: {len(X_train)}, Test seti: {len(X_test)}")

    # Ölçeklendirme
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X_train.columns


def create_mlp_model(input_dim: int):
    model = Sequential([
        Dense(64, activation='relu', kernel_regularizer=l2(0.001), input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    print("\n## MLP Model Yapısı ##")
    model.summary()
    return model


def train_and_evaluate_mlp(model, X_train, X_test, y_train, y_test):
    print("\nMLP model eğitimi başladı.")

    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        epochs=300,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping],
        verbose=0
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    mlp_pred_proba = model.predict(X_test, verbose=0)
    mlp_predictions = (mlp_pred_proba > 0.5).astype(int).ravel()

    print("\n--- MLP Model Performansı ---")
    print(f"Test doğruluğu: {accuracy:.4f}")
    print(classification_report(y_test, mlp_predictions))

    return mlp_predictions, accuracy, history


def train_and_evaluate_sklearn_model(model_name, X_train, X_test, y_train, y_test):
    if model_name == 'Logistic Regression':
        model = LogisticRegression(random_state=42, solver='liblinear')
    elif model_name == 'Random Forest':
        model = RandomForestClassifier(
            random_state=42,
            n_estimators=100,
            max_depth=4
        )
    else:
        raise ValueError("Geçersiz model adı.")

    print(f"\n--- {model_name} modeli eğitimi ---")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\n--- {model_name} model performansı ---")
    print(f"Test doğruluğu: {accuracy:.4f}")
    print(classification_report(y_test, predictions))

    return model, predictions, accuracy


def predict_new_patient(model_name, trained_model, scaler, train_cols, patient_data: dict):
    print(f"\n--- {model_name} gerçek zamanlı tahmin ---")

    new_patient_df = pd.DataFrame([patient_data])
    new_patient_encoded = pd.get_dummies(new_patient_df, columns=CATEGORICAL_COLS, drop_first=True)

    # Eksik kolonları tamamlama
    missing_cols = set(train_cols) - set(new_patient_encoded.columns)
    for c in missing_cols:
        new_patient_encoded[c] = 0

    new_patient_encoded = new_patient_encoded[train_cols]

    # Ölçeklendirme
    new_patient_scaled = scaler.transform(new_patient_encoded)

    # Tahmin
    if model_name == 'MLP':
        prediction_proba = float(trained_model.predict(new_patient_scaled, verbose=0)[0][0])
    else:
        prediction_proba = float(trained_model.predict_proba(new_patient_scaled)[0][1])

    result = "VAR" if prediction_proba > 0.5 else "YOK"

    print(f"Hasta verisi: {patient_data}")
    print(f"Tahmini risk olasılığı (1=Risk Var): {prediction_proba:.4f}")
    print(f"Sonuç: Kalp hastalığı riski: {result} ({'YÜKSEK' if result == 'VAR' else 'DÜŞÜK'})")

    return prediction_proba


def main():
    df = load_data(FILE_PATH)
    if df is None:
        return

    check_perfect_correlation(df.copy())

    X_train, X_test, y_train, y_test, scaler, train_cols = preprocess_data(df)

    # MLP
    input_dim = X_train.shape[1]
    mlp_model = create_mlp_model(input_dim)
    mlp_predictions, mlp_acc, mlp_history = train_and_evaluate_mlp(
        mlp_model, X_train, X_test, y_train, y_test
    )

    # Logistic Regression ve Random Forest
    lr_model, lr_predictions, lr_acc = train_and_evaluate_sklearn_model(
        'Logistic Regression', X_train, X_test, y_train, y_test
    )
    rf_model, rf_predictions, rf_acc = train_and_evaluate_sklearn_model(
        'Random Forest', X_train, X_test, y_train, y_test
    )

    # Örnek hastalar
    PATIENTS = [
        {  # Hasta 1: yüksek risk profili
            'Age': 65, 'Sex': 'M', 'ChestPainType': 'ASY', 'RestingBP': 160,
            'Cholesterol': 300, 'FastingBS': 1, 'RestingECG': 'Normal',
            'MaxHR': 120, 'ExerciseAngina': 'Y', 'Oldpeak': 3.5,
            'ST_Slope': 'Flat'
        },
        {  # Hasta 2: düşük risk profili
            'Age': 40, 'Sex': 'F', 'ChestPainType': 'ATA', 'RestingBP': 110,
            'Cholesterol': 180, 'FastingBS': 0, 'RestingECG': 'ST',
            'MaxHR': 185, 'ExerciseAngina': 'N', 'Oldpeak': 0.0,
            'ST_Slope': 'Up'
        }
    ]

    for i, data in enumerate(PATIENTS):
        print(f"\n{i+1}. HASTA SONUÇ TAHMİNLERİ")
        print("===========================================================")
        predict_new_patient('MLP', mlp_model, scaler, train_cols, data)
        predict_new_patient('Logistic Regression', lr_model, scaler, train_cols, data)
        predict_new_patient('Random Forest', rf_model, scaler, train_cols, data)

    # 1) Confusion Matrix'ler
    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    cm_mlp = confusion_matrix(y_test, mlp_predictions)
    sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('MLP Confusion Matrix')
    plt.xlabel('Tahmin edilen')
    plt.ylabel('Gerçek')

    plt.subplot(1, 3, 2)
    cm_lr = confusion_matrix(y_test, lr_predictions)
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Logistic Regression Confusion Matrix')
    plt.xlabel('Tahmin edilen')
    plt.ylabel('Gerçek')

    plt.subplot(1, 3, 3)
    cm_rf = confusion_matrix(y_test, rf_predictions)
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Random Forest Confusion Matrix')
    plt.xlabel('Tahmin edilen')
    plt.ylabel('Gerçek')

    plt.tight_layout()
    plt.show()

    # 2) Modellerin accuracy karşılaştırma grafiği
    model_names = ['MLP', 'Logistic Regression', 'Random Forest']
    accuracies = [mlp_acc, lr_acc, rf_acc]

    plt.figure(figsize=(6, 4))
    sns.barplot(x=model_names, y=accuracies)
    plt.ylim(0, 1)
    plt.ylabel('Test Doğruluğu')
    plt.title('Modellerin Test Doğruluk Karşılaştırması')
    for i, acc in enumerate(accuracies):
        plt.text(i, acc + 0.01, f"{acc:.2f}", ha='center')
    plt.show()

    # 3) MLP için eğitim vs doğrulama doğruluğu
    plt.figure(figsize=(6, 4))
    plt.plot(mlp_history.history['accuracy'], label='Eğitim Accuracy')
    plt.plot(mlp_history.history['val_accuracy'], label='Doğrulama Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('MLP Eğitim / Doğrulama Accuracy Eğrisi')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


if __name__ == "__main__":
    main()
