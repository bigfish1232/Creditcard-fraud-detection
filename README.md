# Creditcard-fraud-detection
Detectar transações fraudulentas em cartão de crédito num dataset com desbalanceamento severo (0.17% de fraude), onde o custo de errar é assimétrico: deixar passar uma fraude (falso negativo) tende a custar mais caro que bloquear uma transação legítima por engano (falso positivo).

# Detecção de Fraude em Cartão de Crédito

> Comparação entre Logistic Regression e Random Forest, com SMOTE, para
> detecção de fraude em um dataset com desbalanceamento severo (0.17% de
> fraude).

---

## 📌 Problema de negócio

Empresas de meio de pagamento perdem valores significativos todo ano com
fraude em cartão de crédito. Ao mesmo tempo, bloquear transações legítimas
por engano (falso positivo) gera atrito e perda de confiança do cliente.
Esse projeto busca comparar diferentes abordagens de modelagem para
encontrar o melhor equilíbrio entre detectar fraude (recall) e evitar
alarmes falsos (precision).

---

## 🗂️ Dataset

- **Fonte:** [Credit Card Fraud Detection (Kaggle/ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Tamanho:** 284.807 transações, 31 colunas
- **Desbalanceamento:** 99.83% legítimas vs 0.17% fraudulentas (492 casos)
- **Contexto:** transações de cartão europeu ao longo de 2 dias; features
  V1-V28 anonimizadas via PCA por confidencialidade

---

## 🔍 Abordagem

### 1. Análise exploratória (EDA)

Confirmado desbalanceamento severo (492 fraudes em 284.807 transações) e
distribuição assimétrica em `Amount` (média ~R$88, máximo ~R$25.691).

### 2. Tratamento de dados

Nenhum valor ausente no dataset. `Time` e `Amount` escalonados com
`StandardScaler`, com `fit` aplicado **apenas no treino** (após o split,
para evitar vazamento de dado).

### 3. Lidando com desbalanceamento

Testado SMOTE (oversampling sintético da classe minoritária), aplicado
sempre dentro de um `Pipeline` do imblearn durante a validação cruzada,
para evitar vazamento entre folds.

### 4. Modelagem

Três modelos comparados: Logistic Regression (baseline), Logistic
Regression + SMOTE, e Random Forest + SMOTE.

### 5. Validação

`train_test_split` estratificado (80/20) + Cross Validation de 5 folds com
`scoring='recall'`, respeitando a proporção de classes.

### 6. Métrica e threshold

Foco em precision/recall/F1 da classe minoritária (fraude) — accuracy
descartada por ser enganosa nesse nível de desbalanceamento.

---

## 📊 Resultados

| Modelo      | Precision              | Recall               | F1                   |
| ----------- | ---------------------- | -------------------- | -------------------- |
| LR Baseline | [0.8289473684210527]   | [0.6428571428571429] | [0.7241379310344828] |
| LR + SMOTE  | [0.058027079303675046] | [0.9183673469387755] | [0.1091570648878108] |
| RF + SMOTE  | [0.8144329896907216]   | [0.8061224489795918] | [0.8102564102564103] |

**RF + SMOTE** foi o modelo escolhido por oferecer o melhor equilíbrio
entre precision e recall, evitando o excesso de falsos positivos que o
LR + SMOTE isoladamente gerou.

---

Data leakage control: o conjunto de teste foi separado antes da aplicação do SMOTE, e o SMOTE foi aplicado exclusivamente aos dados de treinamento. O conjunto de teste permaneceu com sua distribuição original para avaliação final.
---

## 🔑 Principais variáveis (Feature Importance)

As features mais relevantes segundo o Random Forest foram **V14, V12, V4,
V10 e V11**. Como são variáveis anonimizadas via PCA, não é possível
atribuir significado de negócio direto a cada uma — apenas identificar
quais mais pesam na decisão do modelo.

---

## 💰 Impacto financeiro (estimado)

Considerando um custo hipotético de R$X por fraude não detectada e R$Y por
falso positivo (atrito/suporte ao cliente), o modelo RF+SMOTE representaria
uma redução estimada de Z% no custo total de erros comparado ao baseline
sem tratamento de desbalanceamento. _(valores ilustrativos — dados de custo
real não disponíveis publicamente)_

---

## ⚠️ Limitações

- Dataset já vem limpo e features anonimizadas via PCA — dado real de
  produção teria mais ruído e permitiria engenharia de features com
  significado de negócio explícito.
- Não simula concept drift (mudança de padrão de fraude ao longo do
  tempo), que exigiria retreinamento periódico em produção.
- Threshold de decisão usado foi o padrão (0.5) — em produção, deveria ser
  calibrado com base no custo real de falso positivo vs falso negativo.
- Validação não simula explicitamente uma janela temporal real.

---

## 🔮 Próximos passos

- Testar `average_precision_score` (AUC-PR) como métrica principal.
- Calibrar threshold de decisão com base em custo.
- Testar XGBoost/LightGBM para comparação com Random Forest.

---

## 🛠️ Como rodar

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

---

## 🔗 Links

- [Notebook completo no Kaggle](https://www.kaggle.com/code/fagneroliv30/fraude-credit-card-cc)
- [Dataset original no Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
