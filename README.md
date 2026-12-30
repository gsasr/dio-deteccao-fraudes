# Detecção de fraude em cartões de crédito

**Quantas fraudes a equipe consegue encontrar com a capacidade de revisão disponível?** Com um limite hipotético de 350 revisões a cada 100 mil transações, o XGBoost com limiar 0,86 encontrou 77 de 95 fraudes no teste. Para isso, a equipe teria de avaliar 127 alertas, dos quais 50 eram operações normais. Dezoito fraudes escaparam.

[Notebook executado com tabelas, curvas e explicações](fraudes.ipynb) · [Base de dados indicada pela DIO](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

## Por que avaliar a classe rara

A base contém 284.807 transações e apenas 492 fraudes, cerca de 0,173%. No teste, classificar tudo como normal dá 99,83% de acurácia e não encontra nenhuma fraude. Para decidir se a triagem ajuda, comparo a parcela de fraudes encontradas (recall), a parcela de alertas confirmados (precisão), a média harmônica das duas (F1) e a carga de trabalho da fila.

## Preparação e validação

O notebook lê o CSV diretamente pelo endereço indicado no desafio. Verifica colunas, valores ausentes, finitude e valores negativos em Amount. Mantém uma ocorrência de cada linha idêntica para reduzir o risco de repetições entre treino e teste. As 1.081 repetições podem incluir operações legítimas, pois não há identificador para distingui-las. Restam 283.726 observações distintas e 473 fraudes.

Substituo Amount por log1p(Amount) e mantenho Time e V1 a V28. Divido os dados com estratificação em treino, validação e teste, com 170.235, 56.745 e 56.746 observações, respectivamente. Cada pipeline ajusta o StandardScaler no treino. A regressão logística e o Random Forest usam pesos balanceados. O XGBoost recebe a razão entre as classes do treino.

O GridSearchCV compara quatro combinações em três partições do treino pelo recall da classe 1. A opção com 80 árvores de profundidade 3 atingiu recall médio de 86,94%. Antes de avaliar o teste, escolho o limiar do XGBoost que maximiza o recall na validação dentro da capacidade, usando precisão como desempate. O limite de 350 é uma hipótese do estudo. O escore ponderado não é uma probabilidade calibrada.

## Comparação no teste reservado

| Modelo | Limiar | Recall | Precisão | F1 | Fraudes detectadas | Falsos alertas |
|---|---:|---:|---:|---:|---:|---:|
| Sempre normal | 0,50 | 0,00% | 0,00%¹ | 0,00% | 0 | 0 |
| Regressão logística | 0,50 | 87,37% | 4,98% | 9,43% | 83 | 1.583 |
| Random Forest | 0,50 | 71,58% | 94,44% | 81,44% | 68 | 4 |
| XGBoost | 0,50 | 84,21% | 21,28% | 33,97% | 80 | 296 |
| XGBoost | 0,30 | 85,26% | 10,90% | 19,33% | 81 | 662 |
| **XGBoost selecionado** | **0,86** | **81,05%** | **60,63%** | **69,37%** | **77** | **50** |

¹ Sem alertas, a precisão é indefinida. A tabela usa zero por convenção.

Reduzir o limiar de 0,50 para 0,30 encontrou uma fraude adicional à custa de 366 falsos alertas adicionais. Com 0,86, a taxa no teste foi de 223,8 revisões por 100 mil transações. O Random Forest apresentou o melhor F1 e a maior precisão média na curva de precisão e recall (AP de 0,812). A curva ROC isolada favoreceria o XGBoost, com área de 0,969.

Se a prioridade é reduzir o volume de conferências, o Random Forest merece um piloto. Se a prioridade é capturar mais fraudes dentro da capacidade simulada, o XGBoost selecionado encontrou nove fraudes a mais com 55 revisões adicionais. Não há dados de custos para afirmar qual política maximiza o retorno financeiro. A comparação não otimiza os limiares de todos os modelos.

## O que explica um alerta

O componente V14 respondeu por 38,3% do ganho relativo das divisões no XGBoost. Para entender duas decisões, o notebook calcula TreeSHAP e verifica numericamente a reconstrução dos escores.

- Na primeira fraude encontrada, V14 (+2,792), V12 (+1,411) e V10 (+1,052) elevaram a margem bruta. O escore chegou a 0,99909.
- No primeiro alarme falso, V14 (+1,602) e V4 (+1,380) elevaram a margem. V10 (−0,401) e V1 (−0,372) reduziram o resultado. O escore ficou em 0,87170, pouco acima do corte.

Como os componentes passaram por PCA, não é possível traduzir esses números em motivos específicos de compra. O alerta orienta uma revisão humana. Ele não estabelece intenção ou culpa.

## Extensões ao roteiro da aula

Acrescentei uma regra de referência que sempre responde normal, o controle de linhas repetidas, uma validação independente para 99 limiares, uma restrição de capacidade e a explicação de um erro ao lado de um acerto. A divisão aleatória ainda não testa mudanças temporais. Antes de implantar, seria necessário comparar os modelos em uma janela futura, medir o custo de cada tipo de erro e reavaliar o limite da fila.

## Reprodução

Abra o notebook em um ambiente Jupyter e execute as células na ordem. A base fica fora do repositório e requer conexão com a internet. O ambiente de referência usou Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, Matplotlib 3.10.8, XGBoost 3.0.4 em CPU, SHAP 0.48.0 e Numba 0.62.1. Para preparar um ambiente local com Python 3.12, execute os comandos abaixo na pasta do projeto.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install jupyterlab pandas==2.2.3 numpy==2.3.5 scikit-learn==1.8.0 matplotlib==3.10.8 xgboost==3.0.4 shap==0.48.0 numba==0.62.1
.\.venv\Scripts\python.exe -m jupyterlab fraudes.ipynb
```

A semente é 42. Diferentes versões das bibliotecas e configurações de paralelismo podem alterar ligeiramente os resultados.

## Fontes

- [Desafio da DIO · Detecção de Anomalias em Transações em Python](https://web.dio.me/lab/deteccao-de-anomalias-em-transacoes/learning/e38d0c1c-a7e9-4d74-b79c-9a5584578581)
- [Credit Card Fraud Detection · Machine Learning Group, ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
