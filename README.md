# Identificação de fraudes em cartão de crédito

Projeto de classificação para identificar transações fraudulentas em uma base extremamente desbalanceada. Compara duas estratégias de balanceamento, peso de classe e subamostragem, em vários modelos.

## Base de dados

[Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud), disponível no Kaggle.

- 284.807 transações, das quais 492 são fraudes (0,17%)
- `Time`, `Amount` e as componentes `V1` a `V28`, resultantes de PCA por confidencialidade
- Descrição das colunas: [dicionário de dados](Instru%C3%A7%C3%B5es%20-%2001_dicionario_de_dados.md)

## Método

1. **Análise exploratória:** distribuições, correlações e teste de Mann-Whitney entre fraudes e transações legítimas.
2. **Limpeza:** remoção das transações legítimas com `Amount` fora do intervalo entre os percentis 5 e 95, e das colunas `V13`, `V15`, `V22` e `V25`. Restam 256.580 transações.
3. **Balanceamento**, em dois experimentos:
   - peso de classe (`class_weight` ou `scale_pos_weight`), em `Modelos.ipynb`
   - `RandomUnderSampler` dentro do pipeline, em `Modelos_RUS.ipynb`
4. **Validação:** validação cruzada estratificada com 5 divisões.
5. **Seleção de variáveis** por importância de permutação e **ajuste do XGBoost** com `GridSearchCV`.

A métrica principal é a **precisão média (AUPRC)**. Com menos de 0,2% de fraudes, a acurácia não serve: um modelo que nunca aponta fraude acerta mais de 99% das transações.

## Resultados

### Comparação inicial (precisão média)

| Modelo | Peso de classe | Subamostragem |
|---|---|---|
| XGBoost | **0,887** | **0,761** |
| k-NN | 0,819 | 0,260 |
| Regressão logística | 0,713 | 0,634 |
| Árvore de decisão | 0,601 | 0,019 |
| LightGBM | 0,028 | 0,739 |
| SVC | não avaliado (custo computacional) | 0,729 |
| Dummy (referência) | 0,002 | 0,002 |

O k-NN não usa peso de classe: na primeira coluna, foi treinado sem balanceamento.

### XGBoost ajustado

| Estratégia | Precisão média | Recall | Precisão | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Peso de classe** | **0,888** | 0,837 | **0,918** | **0,875** | 0,985 |
| Subamostragem | 0,779 | 0,925 | 0,049 | 0,094 | 0,986 |

Com peso de classe, o modelo identifica cerca de 84% das fraudes, e 92% dos alertas são fraudes de fato. A subamostragem encontra mais fraudes (92%), mas cerca de 95% dos alertas são falsos.

A ROC AUC é quase igual nas duas estratégias, embora a precisão seja muito diferente. Por isso ela não foi usada para escolher o modelo.

## Como executar

```bash
git clone https://github.com/HilarioMarques/Projeto_Identificar_Fraudes.git
cd Projeto_Identificar_Fraudes

python -m venv .venv
source .venv/bin/activate
pip install pandas pyarrow numpy scipy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm jupyter
```

Baixe a base no Kaggle e salve o arquivo compactado como `dados/creditcard.zip`. Depois execute os notebooks nesta ordem:

1. `notebooks/EDA.ipynb` (gera `dados/creditcard.parquet`)
2. `notebooks/Modelos.ipynb`
3. `notebooks/Modelos_RUS.ipynb`

A busca de hiperparâmetros faz 1.215 treinamentos em cada notebook de modelos.

## Estrutura

```
├── notebooks/      # EDA, modelos e funções em src/
├── modelos/        # reservado para o modelo final
└── relatorios/     # reservado para imagens
```

## Limitações

- O filtro por `Amount` usa o rótulo da classe e é aplicado antes da validação. As métricas não representam o conjunto real de transações e podem estar otimistas.
- A seleção de variáveis e a busca de hiperparâmetros usaram os mesmos dados da avaliação; não há conjunto de teste separado.
- A validação embaralha as transações e não simula a ordem temporal de chegada.
