base_churn = read.csv('Churn_Dataset/Customer Churn.csv')

#usar rename e mutate
library(dplyr)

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
    Tariff_Plan = ifelse(Tariff_Plan == 1,1,0) %>% as.factor(),
    Complains = as.factor(Complains),
    Age_Group = as.factor(Age_Group),
    Charge_Amount = as.factor(Charge_Amount),
    Churn = as.factor(Churn)
    
  )

summary(base_churn)

base_churn %>%
  summarise(across(everything(), ~ sum(. < 0, na.rm = TRUE)))

colSums(is.na(base_churn))
