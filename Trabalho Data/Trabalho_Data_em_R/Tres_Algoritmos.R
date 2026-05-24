base_churn = read.csv('Churn_Dataset/Customer Churn.csv')

#usar rename e mutate
library(dplyr)

#biblioteca para adquirir as métricas
#biblioteca para classificação e treinamento de regressão)
#install.packages("caret", dependencies = TRUE)
library(caret)
#
library(e1071)
library(caTools)
library(ROSE)

library(rpart) #biblioteca para implementar a árvore de decisão
library(randomForest) #biblioteca para implementar a random florest

#operador %>%(pipe)
base_churn <- base_churn %>%
  rename(
    Call_Failure = Call..Failure,
    Subscription_Length_Months = Subscription..Length,
    Total_Number_Calls = Frequency.of.use,
    Total_Number_Text_Message = Frequency.of.SMS,
    Activity_Status = Status,
    Charge_Amount = Charge..Amount,
    Seconds_of_Use = Seconds.of.Use,
    Distinct_Called_Numbers = Distinct.Called.Numbers,
    Age_Group = Age.Group,
    Tariff_Plan = Tariff.Plan,
    Customer_Value = Customer.Value
  )

#usando o mutate para além de mudar os tipos , transformar minhas váriaveis 
#categóricas em fatores para o Naive Bayes
base_churn <- base_churn %>%
  mutate(
    
    #factor é uma função que transforma textos ou números em dados categóricos
    #simplesmente pega o status 1 e 2 e passa para 1(ativo) e 0(não ativo)
    Activity_Status = ifelse(Activity_Status == 1,1,0) %>% as.factor(),
    
    #1 para "pay as you go" e 0 para "contractual"
    Tariff_Plan = ifelse(Tariff_Plan == 1,1,0) %>% as.factor(),
    Complains = as.factor(Complains),
    Age_Group = as.factor(Age_Group),
    Charge_Amount = as.factor(Charge_Amount),
    Churn = as.factor(Churn)
    
  )

summary(base_churn)

#retorn True se algum elemento da minha base for NA e False caso não tenha algum valor NA
any(is.na(base_churn))

base_churn %>%
  #summarise serve para concatenar na tabela inteira onde os números são númericos
  #e trazer a soma dos valores que são iguais a 0
 summarise(across(where(is.numeric),~ sum(. == 0, na.rm=TRUE)))  

#arrumando possíveis 0 que acabam com o calculo de probabilidade 
#quando o teorema de Naive Bayes é usado
variaveis_numericas <- c("Call_Failure", "Subscription_Length_Months",
                         "Total_Number_Calls", "Total_Number_Text_Message",
                         "Seconds_of_Use", "Distinct_Called_Numbers",
                         "Customer_Value")

for(coluna in variaveis_numericas) {
  
  mediana <-  median(base_churn[[coluna]][base_churn[[coluna]] != 0], na.rm = TRUE)
  base_churn[[coluna]][base_churn[[coluna]] == 0] <- mediana
}

#o Naive Bayes não precisa de escalonamento pois é ingenuo e não considera outras colunas para 
#calcular o Churn , idade e churn depois ligaçoes e churn e assim vai.
#mas para o naive bayes atributos zerados como idade zerada atrapalharia 

#entender outliers por meio de visualização
hist(base_churn$Seconds_of_Use, 
     breaks = 50, 
     col = "lightblue", 
     main = "Distribuição de Segundos de Uso - visualizar outliers", 
     xlab = "Segundos")

boxplot(base_churn$Seconds_of_Use, 
     col = "lightblue", 
     main = "Boxplot de Segundos de Uso - visualizar outliers", 
     ylab = "Segundos")

#usando prop.table(table(base_churn$Churn)) para saber se a classe alvo está balanceada
#resulta em 82% em não churn(não evasão) e 15%(evasão) churn positivo.
prop.table(table(base_churn$Churn))

#manter os resultados
set.seed(2)

#cria uma amostra estratificada para treino tendo 70% da população e retorna um vetor 
#contendo os números das linhas escolhidas
divisao = sample.split(base_churn$Churn,SplitRatio = 0.70)

#dividir a base de dados entre treino e teste
base_treino = subset(base_churn,divisao == TRUE)

#base treino recebe todas as linhas que não façam parte das linhas escolhidas para treinamento
base_teste = subset(base_churn,divisao == FALSE)

#balancear a base de treino
base_treino_balanceada <- ovun.sample(Churn ~ .,data = base_treino,method = "over",seed = 2)$data

prop.table(table(base_treino_balanceada$Churn))

#criando o modelo para classificar(classificador/indutor)
#ao inves de usar indices foi usado "Churn ~ ." para prever a coluna de Churn 
#usando todas as outras colunas como atributos preditores
indutor = naiveBayes(Churn ~ .,data = base_treino_balanceada,laplace = 1)

previsoes = predict(indutor,newdata = base_teste)

matriz_confusao = table(base_teste$Churn,previsoes)
#print(matriz_confusao)

confusionMatrix(matriz_confusao, mode = "prec_recall",positive="1")


#Arvóre de decisão
indutor_arvore_decisao <- rpart(Churn ~ .,data = base_treino_balanceada,method = "class")

previsoes_arvore_decisao <- predict(indutor_arvore_decisao,newdata = base_teste,type = "class")

matriz_confusao_arvore_decisao <- table(base_teste$Churn, previsoes_arvore_decisao)
#print(matriz_confusao_arvore_decisao)

confusionMatrix(matriz_confusao_arvore_decisao,mode = "prec_recall", positive = "1")


#Random forest
indutor_random_forest <- randomForest(Churn ~ .,data = base_treino_balanceada,
                                      ntree = 100,
                                      mtry = 3 #quantos atributos são testados por divisão
                                      )

previsoes_random_forest <- predict(indutor_random_forest, newdata = base_teste)

matriz_random_forest <- table(base_teste$Churn, previsoes_random_forest)
#print(matriz_random_forest)

confusionMatrix(matriz_random_forest,mode = "prec_recall" ,positive = "1")
