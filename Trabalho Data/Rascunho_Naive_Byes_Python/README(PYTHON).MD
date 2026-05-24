# Explicação do código — Churn Naive Bayes

Vou passar linha por linha explicando o que cada parte faz e por que foi feita daquele jeito.

---

## Importações

```python
import pandas as pd
import numpy as np
```

O `pandas` é a biblioteca que a gente usa pra trabalhar com tabelas em Python — é basicamente o equivalente ao dataframe do R. O `numpy` entra pra operações numéricas, especialmente lá no final quando precisamos pegar o índice do maior valor entre as probabilidades.

```python
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
```

Aqui a gente importa só o que vai usar do scikit-learn, em vez de importar a biblioteca inteira. O `train_test_split` divide os dados em treino e teste. O `CategoricalNB` e `GaussianNB` são as duas versões do Naive Bayes que vamos usar (mais sobre isso logo abaixo). O `LabelEncoder` converte categorias em números. E as três últimas são as métricas pra avaliar o modelo no final.

---

## Carregando os dados

```python
df = pd.read_csv("Customer_Churn.csv")
```

Lê o arquivo CSV e joga numa variável chamada `df` (abreviação de dataframe, convenção comum). O arquivo precisa estar na mesma pasta do script pra isso funcionar sem passar o caminho completo.

---

## Renomeando as colunas

```python
df.rename(columns={
    "Call  Failure":          "Call_Failure",
    "Subscription  Length":   "Subscription_Length_Months",
    "Frequency of use":       "Total_Number_Calls",
    "Frequency of SMS":       "Total_Number_Text_Message",
    "Status":                 "Activity_Status",
    "Charge  Amount":         "Charge_Amount",
    "Seconds of Use":         "Seconds_of_Use",
    "Distinct Called Numbers": "Distinct_Called_Numbers",
    "Age Group":              "Age_Group",
    "Tariff Plan":            "Tariff_Plan",
    "Customer Value":         "Customer_Value",
}, inplace=True)
```

O CSV vem com nomes de colunas com espaços, letras maiúsculas misturadas e até espaços duplos (repara no `"Call  Failure"` — são dois espaços). Isso é um problema porque acessar `df["Call  Failure"]` é bem mais chato e propenso a erro do que `df["Call_Failure"]`. Então a gente padroniza tudo com underline antes de começar.

O `inplace=True` faz a mudança no próprio `df`, sem precisar criar uma cópia. Sem ele, o rename retornaria um novo dataframe e o original ficaria intocado.

---

## Transformando variáveis categóricas

```python
df["Activity_Status"] = (df["Activity_Status"] == 1).astype(int)
df["Tariff_Plan"] = (df["Tariff_Plan"] == 1).astype(int)
```

No dataset original, `Activity_Status` pode ter os valores 1 e 2. A gente quer transformar isso em binário: 1 pra ativo e 0 pra qualquer outra coisa. O `== 1` retorna `True` ou `False`, e o `.astype(int)` converte pra 1 e 0 respectivamente. Mesma lógica pro `Tariff_Plan`.

Isso é o equivalente ao `ifelse(Activity_Status == 1, 1, 0)` que estava no script R.

---

## Definindo quais colunas são categóricas e quais são numéricas

```python
CAT_COLS = ["Activity_Status", "Tariff_Plan",
            "Complains", "Age_Group", "Charge_Amount", "Churn"]

NUM_COLS = ["Call_Failure", "Subscription_Length_Months",
            "Total_Number_Calls", "Total_Number_Text_Message",
            "Seconds_of_Use", "Distinct_Called_Numbers",
            "Age", "Customer_Value"]
```

Essa separação é importante porque o Naive Bayes em Python não tem uma versão única que lida com os dois tipos ao mesmo tempo (diferente do R). O `CategoricalNB` só funciona bem com variáveis categóricas, e o `GaussianNB` assume que as variáveis numéricas seguem uma distribuição normal. Então a gente precisa saber quais são quais desde o começo.

O `Churn` fica em `CAT_COLS` mas vai ser separado depois como variável alvo — por isso o `[:-1]` que aparece mais na frente.

---

## Verificação dos dados

```python
print("=== Resumo dos dados ===")
print(df.describe(include="all").T[["count", "mean", "min", "max"]])
```

O `.describe()` já faz um resumo estatístico básico. O `.T` transpõe a tabela (vira colunas em linhas) pra ficar mais legível. E o `[["count", "mean", "min", "max"]]` seleciona só as colunas que interessam, evitando poluição na saída.

```python
print("\n=== Valores negativos por coluna ===")
print((df[NUM_COLS] < 0).sum())
```

Checa se existe algum valor negativo nas colunas numéricas — o que seria suspeito em variáveis como "segundos de uso" ou "número de chamadas". O `< 0` retorna uma tabela de True/False e o `.sum()` conta quantos True tem em cada coluna.

```python
print("\n=== Valores ausentes (NA) ===")
print(df.isna().sum())
```

Verifica valores nulos. Se tivesse algum, precisaríamos tratar antes de treinar o modelo. No nosso caso todos retornam 0, então o dataset já está limpo.

---

## Separando X e y, e definindo o seed

```python
SEED = 42
```

O seed garante que o `train_test_split` sempre vai dividir os dados da mesma forma. Isso é essencial pra reprodutibilidade — se você rodar o código amanhã, os resultados vão ser iguais. Como o objetivo é comparar com o modelo do R, os dois precisam usar o mesmo seed.

```python
X_cat = df[CAT_COLS[:-1]].copy()
X_num = df[NUM_COLS].copy()
y = df["Churn"].astype(int)
```

`CAT_COLS[:-1]` pega todas as colunas categóricas menos a última, que é o `Churn` — a variável que queremos prever. O `.copy()` evita um warning do pandas sobre modificações em cópias de dataframes. O `y` é o alvo, convertido pra inteiro (0 ou 1).

---

## Codificando as categóricas em inteiros

```python
le = LabelEncoder()
for col in X_cat.columns:
    X_cat[col] = le.fit_transform(X_cat[col])
```

O `CategoricalNB` exige que as variáveis categóricas sejam representadas como inteiros — ele não aceita strings. O `LabelEncoder` faz exatamente isso: transforma cada categoria única em um número. O loop passa por todas as colunas categóricas e aplica a transformação.

---

## Dividindo em treino e teste

```python
X_cat_train, X_cat_test, \
X_num_train, X_num_test, \
y_train, y_test = train_test_split(
    X_cat, X_num, y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)
```

Divide tudo em 80% pra treino e 20% pra teste. Como passamos três conjuntos (`X_cat`, `X_num`, `y`), o `train_test_split` devolve seis — dois pra cada. As `\` no final das linhas são só pra quebrar a linha sem erro de sintaxe.

O `stratify=y` é importante: garante que a proporção de churns (que é bem menor que a de não-churns) seja mantida tanto no treino quanto no teste. Sem isso, poderia acontecer de o modelo treinar com poucos exemplos de churn por azar.

---

## Treinando os modelos

```python
LAPLACE = 1

nb_cat = CategoricalNB(alpha=LAPLACE)
nb_cat.fit(X_cat_train, y_train)
```

O `alpha=1` é a suavização de Laplace — ela evita que o modelo quebre quando encontra uma combinação de valores que não apareceu no treino (o que daria probabilidade 0 e travaria o cálculo). Com `alpha=1` a gente adiciona um "pseudo-count" de 1 pra cada possibilidade.

```python
nb_num = GaussianNB()
nb_num.fit(X_num_train, y_train)
```

O Gaussiano não tem Laplace porque funciona de forma diferente — ele estima média e desvio padrão de cada variável e usa a distribuição normal pra calcular probabilidades. Não tem risco de probabilidade zero aqui.

---

## Combinando os dois modelos

```python
def predict_hybrid(X_cat, X_num, nb_cat, nb_num):
    log_proba = (
        nb_cat.predict_log_proba(X_cat) +
        nb_num.predict_log_proba(X_num)
    )
    return np.argmax(log_proba, axis=1)
```

Essa é a parte mais importante da adaptação. No R, o `naiveBayes` lida com variáveis mistas internamente. Em Python a gente treinou dois modelos separados, então precisa combinar as predições deles.

A ideia é usar `predict_log_proba` em vez de `predict_proba` — logaritmo transforma multiplicação em soma, o que é mais estável numericamente. Somamos as log-probabilidades dos dois modelos (o que é matematicamente equivalente a multiplicar as probabilidades), e o `np.argmax` pega a classe com maior probabilidade combinada.

```python
y_pred = predict_hybrid(X_cat_test, X_num_test, nb_cat, nb_num)
```

Aplica a função nos dados de teste pra gerar as predições.

---

## Avaliação

```python
print(confusion_matrix(y_test, y_pred))
```

A matriz de confusão mostra quantos acertos e erros o modelo teve, separado por classe. As linhas são os valores reais e as colunas são os previstos.

```python
print(classification_report(y_test, y_pred, target_names=["Não Churn", "Churn"]))
```

Mostra precision, recall e F1-score pra cada classe. O recall de Churn é especialmente importante aqui — um cliente que vai cancelar e o modelo não identificou é pior do que um falso alarme.

```python
print(f"Acurácia geral: {accuracy_score(y_test, y_pred):.4f}")
```

A acurácia geral dá uma visão rápida do desempenho, mas sozinha pode enganar em datasets desbalanceados (como esse, onde churn é minoria). Por isso o `classification_report` acima é mais informativo.