import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score
from imblearn.over_sampling import RandomOverSampler

# Carregar dados
base_churn = pd.read_csv('Churn_Dataset/Customer Churn.csv')

# Renomear colunas
base_churn.rename(columns={
    'Call..Failure': 'Call_Failure',
    'Subscription..Length': 'Subscription_Length_Months',
    'Frequency.of.use': 'Total_Number_Calls',
    'Frequency.of.SMS': 'Total_Number_Text_Message',
    'Status': 'Activity_Status',
    'Charge..Amount': 'Charge_Amount',
    'Seconds.of.Use': 'Seconds_of_Use',
    'Distinct.Called.Numbers': 'Distinct_Called_Numbers',
    'Age.Group': 'Age_Group',
    'Tariff.Plan': 'Tariff_Plan',
    'Customer.Value': 'Customer_Value'
}, inplace=True)

# Transformações
base_churn['Activity_Status'] = (base_churn['Activity_Status'] == 1).astype(int)
base_churn['Tariff_Plan'] = (base_churn['Tariff_Plan'] == 1).astype(int)

categorical_cols = ['Activity_Status', 'Tariff_Plan', 'Complains', 'Age_Group', 'Charge_Amount', 'Churn']
for col in categorical_cols:
    base_churn[col] = base_churn[col].astype('category')

# Substituir zeros por mediana
numeric_vars = ['Call_Failure', 'Subscription_Length_Months', 'Total_Number_Calls',
                'Total_Number_Text_Message', 'Seconds_of_Use', 'Distinct_Called_Numbers',
                'Customer_Value']
for col in numeric_vars:
    non_zero = base_churn[col][base_churn[col] != 0]
    if len(non_zero) > 0:
        med = non_zero.median()
        base_churn.loc[base_churn[col] == 0, col] = med

# Proporção
print("Proporção original do Churn:")
print(base_churn['Churn'].value_counts(normalize=True))

# Features e target
X = base_churn.drop('Churn', axis=1)
y = base_churn['Churn']

# One-hot encoding
X = pd.get_dummies(X, drop_first=False)

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=2, stratify=y
)

# Oversampling
ros = RandomOverSampler(random_state=2)
X_train_bal, y_train_bal = ros.fit_resample(X_train, y_train)

# ------------------- Naive Bayes -------------------
print("\n=== NAIVE BAYES ===")
nb = GaussianNB(var_smoothing=1e-9)
nb.fit(X_train_bal, y_train_bal)
y_pred_nb = nb.predict(X_test)
print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred_nb))
print(f"Precisão (classe 1): {precision_score(y_test, y_pred_nb, pos_label='1'):.4f}")
print(f"Recall (classe 1): {recall_score(y_test, y_pred_nb, pos_label='1'):.4f}")

# ------------------- Árvore de Decisão -------------------
print("\n=== ÁRVORE DE DECISÃO ===")
dt = DecisionTreeClassifier(random_state=2)
dt.fit(X_train_bal, y_train_bal)
y_pred_dt = dt.predict(X_test)
print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred_dt))
print(f"Precisão (classe 1): {precision_score(y_test, y_pred_dt, pos_label='1'):.4f}")
print(f"Recall (classe 1): {recall_score(y_test, y_pred_dt, pos_label='1'):.4f}")

# ------------------- Random Forest -------------------
print("\n=== RANDOM FOREST ===")
rf = RandomForestClassifier(n_estimators=100, max_features=3, random_state=2)
rf.fit(X_train_bal, y_train_bal)
y_pred_rf = rf.predict(X_test)
print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred_rf))
print(f"Precisão (classe 1): {precision_score(y_test, y_pred_rf, pos_label='1'):.4f}")
print(f"Recall (classe 1): {recall_score(y_test, y_pred_rf, pos_label='1'):.4f}")