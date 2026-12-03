# Relatório Técnico: Sobrevivência no Titanic

**Disciplina:** Análise de Dados e Probabilidade
**Integrante:** Davi Duarte Vasconcelos
**Repositório:** <colocar link do GitHub>
**Dataset:** https://www.kaggle.com/competitions/titanic/data

---

## 1. Descrição do dataset
- **Origem:** lista real de passageiros do RMS Titanic (naufrágio de 15/04/1912), compilada pela Encyclopedia Titanica e disponibilizada no Kaggle.
- **Domínio:** histórico e social (sobrevivência em desastre).
- **Instâncias:** 891 passageiros. **Atributos:** 12 originais.

| Atributo | Tipo | Descrição |
|---|---|---|
| PassengerId | identificador | id do registro |
| **Survived** | **qualitativo binário (ALVO)** | 0 = não sobreviveu, 1 = sobreviveu |
| Pclass | qualitativo ordinal | classe do bilhete (1, 2, 3) |
| Name | texto | nome, incluindo o título (Mr, Mrs...) |
| Sex | qualitativo nominal | sexo |
| Age | quantitativo contínuo | idade em anos |
| SibSp | quantitativo discreto | irmãos ou cônjuge a bordo |
| Parch | quantitativo discreto | pais ou filhos a bordo |
| Ticket | texto | número do bilhete |
| Fare | quantitativo contínuo | tarifa paga (£) |
| Cabin | texto | cabine |
| Embarked | qualitativo nominal | porto (C = Cherbourg, Q = Queenstown, S = Southampton) |

## 2. Justificativa da escolha
- São **dados reais** e históricos, não sintéticos.
- O dataset mistura variáveis **qualitativas** (sexo, classe, porto) e **quantitativas** (idade, tarifa, família).
- Ele **exige tratamento**: há 177 idades ausentes (19,9%), 687 cabines ausentes (77%), 2 portos ausentes, 15 tarifas iguais a zero que são inconsistentes e outliers fortes em Fare.
- A variável alvo categórica (`Survived`) é bem definida, e há hipóteses claras para investigar ("mulheres e crianças primeiro", desigualdade entre classes).

## 3. Tratamentos aplicados
Todo o código está em `src/pipeline.py`, função `limpar()`.

| # | Tratamento | O que foi feito | Por quê | Impacto esperado |
|---|---|---|---|---|
| 1 | Duplicatas | `drop_duplicates` ignorando o PassengerId | Garantir que cada pessoa seja contada uma única vez | 0 removidas. A verificação confirma a integridade dos dados. |
| 2 | Inconsistência em Fare | 15 tarifas iguais a 0 viraram ausentes (NaN) | Tarifa 0 não é um preço real: são funcionários da White Star ou convidados. Como valor, ela distorceria a média e a relação entre classe e tarifa. | Evita tratar passageiros de 1ª classe como "baratos". |
| 3 | Título (engenharia) | Título extraído do nome por regex. Mlle/Ms viraram Miss, Mme virou Mrs, e títulos com menos de 10 ocorrências viraram "Raro". | O título carrega informação de idade e estado civil (Master = menino) | Permite imputar a idade de forma mais precisa. |
| 4 | Age ausente (177) | Mediana por **Título + Classe** | A mediana global (28) daria a mesma idade para meninos ("Master", ~4 anos) e senhores. A mediana é robusta à assimetria. | Preserva a distribuição etária e a relação entre idade e sobrevivência. |
| 5 | Embarked ausente (2) | Moda ("S") | São poucos casos em uma variável categórica, e a moda é a imputação de menor risco | Impacto desprezível. Mantém os 891 registros. |
| 6 | Fare ausente (15, vindas do item 2) | Mediana da classe | A tarifa depende fortemente da classe | Mantém a coerência entre classe e tarifa. |
| 7 | Cabin (77% ausente) | Descartada e substituída pelo indicador `HasCabin` | Imputar 77% dos valores seria inventar dados. Ainda assim, *ter* cabine registrada é informativo (correlação de 0,32 com Survived). | Aproveita a informação sem criar dados falsos. |
| 8 | Outliers em Fare | O IQR detectou 116 valores acima de £66,30. **Não foram removidos**: aplicou-se `log1p` (Fare_log). | Não são erros: são bilhetes caros e legítimos (até £512). Removê-los apagaria parte da 1ª classe. | Reduz a assimetria e a influência na Regressão Logística sem perder registros. |
| 9 | Conversão de tipos | Survived e Pclass para int. Sex e Embarked para category. Sex_bin binário. One-hot em Embarked. | Os modelos exigem entrada numérica, e o one-hot evita impor ordem a portos | Viabiliza os modelos. |
| 10 | Engenharia de atributos | `FamilySize = SibSp + Parch + 1`, `IsAlone`, `FamilyGroup`, `AgeGroup` (6 faixas), `FareBand` (quartis) | O Bayes por contagem precisa de atributos **discretos**, e o tamanho da família tem efeito não linear | Gera os atributos usados no Bayes e revela padrões novos. |
| 11 | Padronização | `StandardScaler` (z-score), apenas na Regressão Logística e ajustado só no treino | A Regressão Logística com regularização é sensível à escala (Age vai até 80, IsAlone vale 0 ou 1). A árvore não precisa. Ajustar só no treino evita vazamento de dados. | Coeficientes comparáveis e convergência estável. |
| 12 | Remoção de colunas | Name, Ticket e Cabin | Texto livre ou identificador, sem valor preditivo direto depois da extração | Reduz o ruído. |

Trecho de código (imputação de idade):
```python
df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
```

## 4. Insights da análise exploratória
As referências são aos gráficos da Seção 1 do dashboard.

1. **Balanceamento (Gráfico 1):** 61,6% não sobreviveram e 38,4% sobreviveram. As classes são levemente desbalanceadas, por isso a acurácia sozinha não basta e também foram usados F1 e recall.
2. **Sexo é o fator dominante (Gráfico 2):** 74,2% das mulheres sobreviveram contra 18,9% dos homens. É a maior correlação com o alvo (r = 0,54) e confirma o protocolo "mulheres e crianças primeiro".
3. **Classe social (Gráfico 2):** a sobrevivência foi de 63,0% na 1ª classe, 47,3% na 2ª e 24,2% na 3ª (r = −0,34). As cabines da 3ª classe ficavam mais longe dos botes.
4. **Idade (Gráfico 3):** crianças de até 12 anos tiveram 57,5% de sobrevivência, contra 29,2% dos jovens adultos (19–30) e 22,7% dos idosos. A correlação linear de Age com o alvo é quase nula (r = −0,06) porque a relação **não é linear**: há vantagem nas pontas jovens. Isso justifica discretizar a idade em faixas.
5. **Tarifa (Gráfico 5, correlação):** a distribuição é muito assimétrica, com outliers. Quem pagou mais sobreviveu mais (r = 0,25), mas a tarifa está muito ligada à classe (r = −0,56 entre tarifa e classe).
6. **Família (Gráfico 4):** famílias pequenas (2–4 pessoas) tiveram 57,9% de sobrevivência, quem viajava sozinho 30,4% e famílias grandes (5 ou mais) apenas 16,1%. Também é uma relação não linear: FamilySize tem r = 0,02, mesmo sendo muito informativa.
7. **Porto (análise complementar):** Cherbourg teve 55,4% de sobrevivência contra 33,9% em Southampton. Porém 51% dos embarcados em Cherbourg eram de 1ª classe, e 94% dos de Queenstown eram de 3ª. O efeito do porto é, em grande parte, um **efeito de confusão** da classe.

**Conclusão da EDA:** a sobrevivência foi determinada principalmente por **sexo, classe e idade (ser criança)**, seguidos de família e tarifa.

## 5. Análise probabilística: Teorema de Bayes
**Alvo:** C ∈ {0 = não sobreviveu, 1 = sobreviveu}.
**Preditoras (discretas):** Sex, Pclass, AgeGroup, FamilyGroup, Embarked e FareBand.

$$P(C\mid X)=\frac{P(C)\cdot P(X\mid C)}{P(X)},\qquad P(X\mid C)\approx\prod_i P(x_i\mid C),\qquad P(X)=\sum_c P(c)\prod_i P(x_i\mid c)$$

- **Priori P(C):** frequência de cada classe. No dataset completo, P(0) = 0,6162 e P(1) = 0,3838. No treino (668 registros), P(0) = 0,6168 e P(1) = 0,3832.
- **Verossimilhança P(xᵢ|C):** proporção de passageiros da classe C com o valor xᵢ, com **suavização de Laplace**: (contagem + 1) / (n_C + k), em que k é o número de categorias do atributo. A suavização evita que uma combinação nunca vista no treino zere todo o produto.
- **Hipótese ingênua:** os atributos são tratados como independentes dado C. É uma simplificação: por exemplo, Pclass e FareBand são correlacionados, o que "conta duas vezes" a evidência e deixa as probabilidades mais extremas.
- **Posteriori:** P(C)·∏P(xᵢ|C) é calculado para cada classe e dividido pela soma (a evidência P(X)), o que normaliza o resultado para somar 1.

A implementação é manual (classe `BayesManual`), sem o `GaussianNB`/`CategoricalNB` do sklearn. O dashboard mostra cada passo (priori, verossimilhanças, produto, evidência e posteriori) para qualquer passageiro informado.

**Exemplo:** mulher, 1ª classe, 31–45 anos, família pequena, embarcou em Cherbourg, tarifa alta. O resultado é P(sobreviveu|X) = 99,2%. Cada evidência ("female", "1ª classe" etc.) é muito mais provável entre sobreviventes, o que multiplica a razão a favor da classe 1 e supera a priori desfavorável (38%).
**Interpretação:** a priori diz que "sem saber nada, 38% sobrevivem". Cada atributo observado atualiza essa crença, e a posteriori é a crença revisada depois de ver os dados.

## 6. Resultados da classificação
Divisão estratificada: 75% treino (668) e 25% teste (223), com `random_state = 42`.

| Modelo | Acurácia | Precisão | Recall | F1 | Matriz [[VN, FP], [FN, VP]] |
|---|---|---|---|---|---|
| Naive Bayes (manual) | 0,735 | 0,642 | 0,709 | 0,674 | [[103, 34], [25, 61]] |
| Árvore de Decisão (prof. 4) | 0,771 | **0,830** | 0,512 | 0,633 | [[128, 9], [42, 44]] |
| Regressão Logística | **0,794** | 0,727 | **0,744** | **0,736** | [[113, 24], [22, 64]] |

**Comparação:**
- A **Regressão Logística** foi a melhor no geral (maior acurácia e F1). Os sinais dos coeficientes confirmam a EDA: Sex_bin positivo, Pclass negativo e Age negativo.
- A **Árvore** é a mais "conservadora": tem alta precisão (quando prevê sobrevivência, acerta 83%), mas baixo recall (deixa de identificar 49% dos sobreviventes). Sua importância de atributos coloca **Sex** e **Pclass** no topo, como na EDA.
- O **Naive Bayes** teve desempenho um pouco menor, por causa da hipótese de independência (classe e tarifa redundantes) e da perda de informação ao discretizar. Mesmo assim, tem bom recall e é o método mais **interpretável** probabilisticamente.
- Os três métodos concordam nos fatores principais, o que dá **robustez às conclusões**.
## 7. Conclusões
- A sobrevivência no Titanic **não foi aleatória**: sexo, classe socioeconômica e idade foram decisivos, e os três métodos independentes confirmaram isso.
- O Teorema de Bayes mostrou como a evidência atualiza uma crença inicial (priori de 38%) até probabilidades próximas de 0 ou 1 para perfis extremos.

**Limitações:**
- Amostra pequena (891 registros), sem dados de tripulantes.
- A idade imputada (20%) introduz incerteza.
- A hipótese de independência do Naive Bayes é violada.
- A discretização perde informação.
- As imputações (idade e tarifa) foram calculadas na base inteira antes da divisão treino/teste, o que causa um pequeno vazamento de informação. O ideal seria calcular as medianas só no treino.
- O resultado vem de uma única divisão treino/teste; diferenças de 2 a 3 pontos entre os modelos podem mudar com outra divisão.
- Correlação não implica causalidade (veja o caso do porto).
