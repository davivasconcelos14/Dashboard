# Declaração de Uso de IA Generativa

**Disciplina:** Análise de Dados e Probabilidade
**Aluno:** Davi Duarte Vasconcelos
**Ferramentas:** Claude (Anthropic), via Claude Code, e Gemini (Google)

## 1. O que foi feito com IA
O uso de IA foi amplo, e declaro aqui com transparência:

- **Código:** a IA gerou o código do projeto:
  - a limpeza dos dados e a engenharia de atributos (`src/pipeline.py`);
  - o Naive Bayes implementado manualmente (classe `BayesManual`);
  - a Árvore de Decisão e a Regressão Logística;
  - os gráficos (`src/graficos.py`);
  - o dashboard em Streamlit (`app.py` e `paginas/`).
- **Texto:** a IA escreveu o rascunho do relatório técnico, do README e desta declaração.
- **Escolha do dataset:** a IA sugeriu o dataset do Titanic por ter dados reais que precisam de tratamento.
- **Estudo:** usei a IA como professor particular. Ela me explicou os conceitos, me ajudou a montar o roteiro da apresentação e fez perguntas simulando a arguição.

## 2. Objetivo de aprendizado
Meu objetivo foi ter um exemplo completo e funcionando de um projeto de análise de dados para entender cada etapa:
- por que e como tratar valores ausentes e outliers;
- como ler os gráficos e as correlações;
- como o Teorema de Bayes calcula a probabilidade a priori, a verossimilhança e a posteriori;
- como comparar classificadores com acurácia, precisão, recall, F1 e matriz de confusão.

## 3. Dificuldades que justificaram o uso
- Eu não sabia por onde começar um projeto desse tamanho nem como organizar o código em Python.
- Tive dificuldade em entender o Teorema de Bayes aplicado a vários atributos e em implementá-lo sem biblioteca.
- Não conhecia as bibliotecas usadas (pandas, scikit-learn, plotly e streamlit).
- Como fiz o trabalho sozinho, precisei de apoio para estruturar o relatório e preparar a apresentação.

## 4. O que eu fiz para aprender
- Executei o pipeline e o dashboard e conferi se os números do relatório batiam com a saída do programa.
- Estudei cada página do dashboard e refiz à mão o cálculo de Bayes para P(sobreviver | mulher) = 0,38 × 0,68 ÷ 0,35 ≈ 0,74.
- Ensaiei a apresentação e respondi a perguntas simuladas sobre os tratamentos, o Teorema de Bayes e os algoritmos.
