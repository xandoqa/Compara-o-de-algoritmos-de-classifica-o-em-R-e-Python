"""
Churn Prediction - Naive Bayes
Equivalente ao script R (TodosAqui.R), com mesmo pré-processamento,
seed e suavização de Laplace para comparação de desempenho.
peguei o primeiro rascunhos que fiz, sem sintaxe, e joguei no claude para organizar detalhadamente mais como eu queria que o código rodasse. isso é para você ter uma noção geral.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# ─────────────────────────────────────────
# 1. CARREGAR DADOS
# ─────────────────────────────────────────
df = pd.read_csv("Customer_Churn.csv")

# ─────────────────────────────────────────
# 2. PRÉ-PROCESSAMENTO  (espelho do R)
# ─────────────────────────────────────────

# 2.1 Renomear colunas (equivalente ao rename() do dplyr)
df.rename(columns={
    "Call  Failure":          "Call_Failure",
    "Subscription  Length":   "Subscription_Length_Months",
    "Frequency of use":       "Total_Number_Calls",
    "Frequency of SMS":       "Total_Number_Text_Message",
    "Status":                 "Activity_Status",
    "Charge  Amount":         "Charge_Amount",
    "Seconds of Use":         "Seconds_of_Use",
    "Distinct Called Numbers":"Distinct_Called_Numbers",
    "Age Group":              "Age_Group",
    "Tariff Plan":            "Tariff_Plan",
    "Customer Value":         "Customer_Value",
}, inplace=True)

# 2.2 Transformar variáveis categóricas (equivalente ao mutate() do R)
#     Activity_Status: 1 → 1 (ativo), qualquer outro → 0
df["Activity_Status"] = (df["Activity_Status"] == 1).astype(int)
#     Tariff_Plan: 1 → 1, qualquer outro → 0
df["Tariff_Plan"]     = (df["Tariff_Plan"] == 1).astype(int)

# Colunas categóricas (factors no R)
CAT_COLS = ["Activity_Status", "Tariff_Plan",
            "Complains", "Age_Group", "Charge_Amount", "Churn"]

# Colunas numéricas contínuas
NUM_COLS = ["Call_Failure", "Subscription_Length_Months",
            "Total_Number_Calls", "Total_Number_Text_Message",
            "Seconds_of_Use", "Distinct_Called_Numbers",
            "Age", "Customer_Value"]

# 2.3 Verificação (equivalente ao summary + colSums do R)
print("=== Resumo dos dados ===")
print(df.describe(include="all").T[["count","mean","min","max"]])
print("\n=== Valores negativos por coluna ===")
print((df[NUM_COLS] < 0).sum())
print("\n=== Valores ausentes (NA) ===")
print(df.isna().sum())

# ─────────────────────────────────────────
# 3. DIVISÃO TREINO / TESTE
#    Mesmo seed do R para reprodutibilidade
# ─────────────────────────────────────────
SEED = 42  # troque para o seed que o professor definiu

X_cat = df[CAT_COLS[:-1]].copy()   # variáveis categóricas preditoras
X_num = df[NUM_COLS].copy()         # variáveis numéricas preditoras
y     = df["Churn"].astype(int)

# Codificar categóricas em inteiros (CategoricalNB exige isso)
le = LabelEncoder()
for col in X_cat.columns:
    X_cat[col] = le.fit_transform(X_cat[col])

X_cat_train, X_cat_test, \
X_num_train, X_num_test, \
y_train, y_test = train_test_split(
    X_cat, X_num, y,
    test_size=0.2,
    random_state=SEED,
    stratify=y          # mantém proporção de Churn
)

# ─────────────────────────────────────────
# 4. NAIVE BAYES
#    • CategoricalNB  → variáveis categóricas  (alpha = Laplace)
#    • GaussianNB     → variáveis numéricas
#    Combinamos as probabilidades log para um classificador híbrido
# ─────────────────────────────────────────
LAPLACE = 1  # suavização de Laplace (alpha), mesmo que no R

# 4.1 Treinar modelos separados
nb_cat = CategoricalNB(alpha=LAPLACE)
nb_cat.fit(X_cat_train, y_train)

nb_num = GaussianNB()
nb_num.fit(X_num_train, y_train)

# 4.2 Combinar log-probabilidades (fusão de classificadores)
def predict_hybrid(X_cat, X_num, nb_cat, nb_num):
    log_proba = (
        nb_cat.predict_log_proba(X_cat) +
        nb_num.predict_log_proba(X_num)
    )
    return np.argmax(log_proba, axis=1)

y_pred = predict_hybrid(X_cat_test, X_num_test, nb_cat, nb_num)

# ─────────────────────────────────────────
# 5. AVALIAÇÃO
# ─────────────────────────────────────────
print("\n=== Matriz de Confusão ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Métricas de Desempenho ===")
print(classification_report(y_test, y_pred,
                             target_names=["Não Churn", "Churn"]))

print(f"Acurácia geral: {accuracy_score(y_test, y_pred):.4f}")
