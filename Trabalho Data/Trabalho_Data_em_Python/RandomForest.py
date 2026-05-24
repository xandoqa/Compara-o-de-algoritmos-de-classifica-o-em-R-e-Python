import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import LabelEncoder

# Carregar dados
base_churn = pd.read_csv('Churn_Dataset/Customer Churn.csv')

# Renomear colunas conforme o script R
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

# Transformações conforme o mutate do R
base_churn['Activity_Status'] = (base_churn['Activity_Status'] == 1).astype(int)
base_churn['Tariff_Plan'] = (base_churn['Tariff_Plan'] == 1).astype(int)

# Colunas que devem ser categóricas
categorical_cols = ['Activity_Status', 'Tariff_Plan', 'Complains', 'Age_Group', 'Charge_Amount', 'Churn']
for col in categorical_cols:
    base_churn[col] = base_churn[col].astype('category')

# Verificar NAs
print("Valores NA:", base_churn.isna().sum().sum())

# Substituir zeros em variáveis numéricas pela mediana dos valores não-zero
numeric_vars = ['Call_Failure', 'Subscription_Length_Months', 'Total_Number_Calls',
                'Total_Number_Text_Message', 'Seconds_of_Use', 'Distinct_Called_Numbers',
                'Customer_Value']

for col in numeric_vars:
    non_zero = base_churn[col][base_churn[col] != 0]
    if len(non_zero) > 0:
        med = non_zero.median()
        base_churn.loc[base_churn[col] == 0, col] = med

# Proporção da classe alvo
print("Proporção original do Churn:")
print(base_churn['Churn'].value_counts(normalize=True))

# Separar features e target
X = base_churn.drop('Churn', axis=1)
y = base_churn['Churn']

# Converter categóricas para numérico (one-hot encoding)
X = pd.get_dummies(X, drop_first=False)

# Dividir treino/teste (estratificado)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=2, stratify=y
)

# Balanceamento da classe (oversampling)
ros = RandomOverSampler(random_state=2)
X_train_bal, y_train_bal = ros.fit_resample(X_train, y_train)

print("Proporção após oversampling:")
print(pd.Series(y_train_bal).value_counts(normalize=True))

# Treinar Random Forest (ntree=100, mtry=3)
rf = RandomForestClassifier(n_estimators=100, max_features=3, random_state=2)
rf.fit(X_train_bal, y_train_bal)

# Predição e avaliação
y_pred = rf.predict(X_test)

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusão:\n", cm)

# Métricas de precisão e recall (positive class = '1')
precision = precision_score(y_test, y_pred, pos_label='1')
recall = recall_score(y_test, y_pred, pos_label='1')
print(f"Precisão (classe 1): {precision:.4f}")
print(f"Recall (classe 1): {recall:.4f}")

print("\nRelatório de classificação completo:")
print(classification_report(y_test, y_pred))