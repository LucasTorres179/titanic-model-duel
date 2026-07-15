# Titanic — Duelo de Modelos (Random Forest vs XGBoost)

Projeto final do curso de Ciência de Dados: previsão de sobrevivência de passageiros do Titanic, aplicando os conceitos trabalhados ao longo do curso (combinação de modelos/ensemble, álgebra linear por trás da otimização dos modelos, PCA, K-means, probabilidade, inferência estatística e regressão).

Competição de referência: [Titanic - Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic).

---

## 1. Coleta de Dados

Os dados utilizados são os arquivos oficiais da competição do Kaggle:

- `data/train.csv` — 891 passageiros, com a variável alvo `Survived` (1 = sobreviveu, 0 = não sobreviveu).
- `data/test.csv` — 418 passageiros, sem a variável alvo (usado para gerar a submissão final avaliada pelo Kaggle).

Cada passageiro é descrito por variáveis demográficas e de viagem: classe da passagem (`Pclass`), nome (`Name`), sexo (`Sex`), idade (`Age`), número de irmãos/cônjuges a bordo (`SibSp`), número de pais/filhos a bordo (`Parch`), número da passagem (`Ticket`), valor pago (`Fare`), cabine (`Cabin`) e porto de embarque (`Embarked`).

**Qualidade dos dados na coleta:**
- `Age` estava faltando em ~20% dos registros (177 no treino, 86 no teste).
- `Cabin` estava faltando em mais de 75% dos registros.
- `Embarked` (2 registros) e `Fare` (1 registro) tinham poucos valores faltantes.

---

## 2. Modelagem

### 2.1 Tratamento e engenharia de features

- **`Age`**: imputada pela mediana agrupada por `Pclass` + `Title` (mais precisa que uma mediana única, já que idade varia bastante por classe social e título).
- **`Title`**: extraído do nome (Mr, Mrs, Miss, Master, Rare) — forte indicador combinado de idade, gênero e status social.
- **`HasCabin`**: variável binária indicando se a cabine foi registrada (proxy de classe social/localização no navio, já que a coluna original tinha excesso de nulos para ser usada diretamente).
- **`FamilySize`** e **`IsAlone`**: derivadas de `SibSp` + `Parch`, capturando o efeito do tamanho do grupo familiar a bordo.
- **`Embarked`** e **`Fare`**: imputados por moda e mediana, respectivamente.
- Variáveis categóricas (`Sex`, `Embarked`, `Title`) codificadas via Label Encoding / One-Hot Encoding.
- Todas as variáveis numéricas padronizadas (`StandardScaler`).

### 2.2 Análise exploratória

![Sobrevivência por sexo e classe](images/01_sobrevivencia_sexo_classe.png)

Os dois padrões mais fortes do dataset: mulheres sobreviveram muito mais que homens ("mulheres e crianças primeiro"), e passageiros de 1ª classe tiveram taxa de sobrevivência bem maior que os de 3ª classe.

### 2.3 O duelo: Random Forest vs XGBoost

Dois modelos foram colocados em duelo direto, cada um otimizado via `GridSearchCV` com validação cruzada estratificada (5 folds):

- **Random Forest**: grade de busca sobre `n_estimators`, `max_depth`, `min_samples_leaf` e `class_weight`.
- **XGBoost**: grade de busca sobre `n_estimators`, `max_depth` e `learning_rate`.

![Comparação dos modelos](images/02_comparacao_modelos.png)

| Métrica | Random Forest | XGBoost |
|---|---|---|
| Acurácia (validação) | **0.8045** | 0.7989 |
| F1-score (validação) | **0.7586** | 0.7273 |
| F1-score médio (CV) | **0.7869** | 0.7693 |

O **Random Forest venceu o duelo** em todas as métricas. Numa base pequena como essa (891 linhas de treino), o bagging do Random Forest tende a generalizar melhor do que o boosting sequencial do XGBoost, que costuma precisar de mais dados para mostrar sua vantagem.

### 2.4 Importância das variáveis

![Feature importance](images/03_feature_importance.png)

`Title_Mr` e `Sex_encoded` aparecem no topo — confirmando numericamente o padrão histórico de "mulheres e crianças primeiro". `Fare` e `Pclass` (proxies de classe social) também pesam bastante.

---

## 3. Conclusões

- As variáveis mais decisivas para prever sobrevivência foram, nessa ordem: **título/sexo do passageiro**, **valor da passagem** e **classe social** — reforçando que o desastre não afetou todos os passageiros de forma igual, e sim seguiu um padrão social e demográfico bem definido.
- O **Random Forest superou o XGBoost** nesse problema específico, mostrando que o modelo mais "avançado" nem sempre é o melhor — o tamanho e a natureza da base de dados importam tanto quanto a sofisticação do algoritmo.
- A engenharia de features (`Title`, `HasCabin`, `FamilySize`) teve papel relevante na qualidade final do modelo, mostrando que criar boas variáveis derivadas costuma valer tanto quanto (ou mais que) trocar de algoritmo.
- O modelo final foi retreinado com 100% da base de treino disponível e usado para gerar as previsões em `data/submission.csv`, prontas para envio na competição do Kaggle.

---

## Estrutura do repositório

```
titanic-model-duel/
├── README.md
├── notebook/
│   └── MOD41_EXERCICIO_DUELOFINAL_RESOLVIDO.ipynb
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── submission.csv
└── images/
    ├── 01_sobrevivencia_sexo_classe.png
    ├── 02_comparacao_modelos.png
    └── 03_feature_importance.png
```
