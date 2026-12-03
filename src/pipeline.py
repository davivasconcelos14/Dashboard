"""
Pipeline do projeto: limpeza -> engenharia de atributos -> Bayes (manual) -> classificadores.
Autor: Davi Duarte Vasconcelos
Dataset: Titanic (Kaggle) - https://www.kaggle.com/competitions/titanic/data
Variável alvo: Survived (0 = não sobreviveu, 1 = sobreviveu)

Este módulo não depende do Streamlit: pode ser executado direto com
    python src/pipeline.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "titanic.csv"
CLEAN = ROOT / "data" / "titanic_limpo.csv"
OUT = ROOT / "outputs"

# Atributos categóricos usados pelo Bayes (todos discretos -> P(X|C) por contagem)
BAYES_FEATURES = ["Sex", "Pclass", "AgeGroup", "FamilyGroup", "Embarked", "FareBand"]
# Atributos usados pelos classificadores do scikit-learn
ML_FEATURES = ["Pclass", "Sex_bin", "Age", "Fare_log", "FamilySize", "IsAlone",
               "Embarked_C", "Embarked_Q", "Embarked_S"]

AGE_BINS = [0, 12, 18, 30, 45, 60, 120]
AGE_LABELS = ["Criança (0-12)", "Adolescente (13-18)", "Jovem adulto (19-30)",
              "Adulto (31-45)", "Meia-idade (46-60)", "Idoso (60+)"]
FARE_BINS = [-0.01, 7.91, 14.45, 31.0, 1e9]          # quartis da tarifa
FARE_LABELS = ["Baixa", "Média-baixa", "Média-alta", "Alta"]
FAMILY_LABELS = ["Sozinho", "Pequena (2-4)", "Grande (5+)"]


# --------------------------------------------------------------------------- #
# 1. LIMPEZA E TRATAMENTO
# --------------------------------------------------------------------------- #
def limpar(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    log = log if log is not None else []
    df = df.copy()
    log.append(f"Registros brutos: {len(df)} | colunas: {df.shape[1]}")
    log.append(f"Valores ausentes brutos: {df.isna().sum()[lambda s: s > 0].to_dict()}")

    # 1.1 Duplicatas
    antes = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "PassengerId"])
    log.append(f"Duplicatas removidas: {antes - len(df)}")

    # 1.2 Registros inconsistentes: tarifa 0 (tripulantes/convidados, não pagantes)
    zero = (df["Fare"] == 0).sum()
    df.loc[df["Fare"] == 0, "Fare"] = np.nan          # tratados como ausentes
    log.append(f"Tarifas = 0 convertidas em ausentes: {zero}")

    # 1.3 Engenharia: título extraído do nome (usado para imputar idade)
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    raros = df["Title"].value_counts()[lambda s: s < 10].index
    df.loc[df["Title"].isin(raros), "Title"] = "Raro"

    # 1.4 Ausentes
    # Age (~20%): mediana por Título + Classe (mais fiel do que a mediana global)
    n_age = df["Age"].isna().sum()
    df["AgeImputed"] = df["Age"].isna().astype(int)
    df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
    df["Age"] = df["Age"].fillna(df["Age"].median())
    log.append(f"Age imputada (mediana por Title+Pclass): {n_age}")
    # Embarked (2 casos): moda
    n_emb = df["Embarked"].isna().sum()
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    log.append(f"Embarked imputado com a moda: {n_emb}")
    # Fare: mediana da classe
    n_fare = df["Fare"].isna().sum()
    df["Fare"] = df.groupby("Pclass")["Fare"].transform(lambda s: s.fillna(s.median()))
    log.append(f"Fare imputada (mediana por Pclass): {n_fare}")
    # Cabin (~77% ausente): inviável imputar -> vira indicador binário
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    log.append("Cabin (77% ausente) substituída pelo indicador HasCabin e descartada")

    # 1.5 Outliers em Fare (IQR): não são erros (cabines de luxo), então
    # aplicamos transformação log em vez de remover
    q1, q3 = df["Fare"].quantile([.25, .75])
    lim = q3 + 1.5 * (q3 - q1)
    log.append(f"Outliers de Fare (> {lim:.2f} pelo IQR): {(df['Fare'] > lim).sum()} -> log1p")
    df["Fare_log"] = np.log1p(df["Fare"])

    # 1.6 Conversão de tipos
    df["Survived"] = df["Survived"].astype(int)
    df["Pclass"] = df["Pclass"].astype(int)
    df["Sex"] = df["Sex"].astype("category")
    df["Embarked"] = df["Embarked"].astype("category")

    # 1.7 Engenharia de atributos
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["FamilyGroup"] = pd.cut(df["FamilySize"], [0, 1, 4, 20], labels=FAMILY_LABELS).astype(str)
    df["AgeGroup"] = pd.cut(df["Age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    df["FareBand"] = pd.cut(df["Fare"], FARE_BINS, labels=FARE_LABELS).astype(str)
    df["Sex_bin"] = (df["Sex"] == "female").astype(int)
    for p in ["C", "Q", "S"]:
        df[f"Embarked_{p}"] = (df["Embarked"] == p).astype(int)

    # Colunas sem valor preditivo (identificadores / texto livre)
    df = df.drop(columns=["Cabin", "Ticket", "Name"])
    log.append(f"Registros finais: {len(df)} | colunas: {df.shape[1]}")
    return df


# --------------------------------------------------------------------------- #
# 2. NAIVE BAYES IMPLEMENTADO À MÃO
# --------------------------------------------------------------------------- #
class BayesManual:
    """P(C|X) = P(C) * prod P(x_i|C) / P(X), com suavização de Laplace (alpha=1)."""

    def __init__(self, features, alpha=1.0):
        self.features, self.alpha = features, alpha

    def fit(self, df, alvo="Survived"):
        self.classes = [int(c) for c in sorted(df[alvo].unique())]
        n = len(df)
        # Priori: frequência relativa de cada classe
        self.priori = {c: float((df[alvo] == c).sum() / n) for c in self.classes}
        # Verossimilhança: P(x_i = v | C) = (cont(v, C) + alpha) / (cont(C) + alpha*k)
        self.veross = {}
        for f in self.features:
            valores = sorted(df[f].astype(str).unique())
            k = len(valores)
            self.veross[f] = {}
            for c in self.classes:
                sub = df.loc[df[alvo] == c, f].astype(str)
                cont = sub.value_counts()
                self.veross[f][c] = {v: float((cont.get(v, 0) + self.alpha) / (len(sub) + self.alpha * k))
                                     for v in valores}
        return self

    def detalhar(self, x: dict):
        """Retorna todos os passos do cálculo para um exemplo."""
        conj = {}
        for c in self.classes:
            p = self.priori[c]
            for f in self.features:
                p *= self.veross[f][c].get(str(x[f]), 1e-9)
            conj[c] = p                                  # P(C) * P(X|C)
        evidencia = sum(conj.values())                   # P(X)
        post = {c: conj[c] / evidencia for c in self.classes}
        return {"priori": self.priori, "conjunta": conj, "evidencia": evidencia, "posteriori": post}

    def evolucao(self, x: dict):
        """P(sobreviver) depois de cada evidência acrescentada (atualização da crença)."""
        p0, p1 = self.priori[0], self.priori[1]
        passos = [("Priori", None, p1 / (p0 + p1), None)]
        for f in self.features:
            l0, l1 = self.veross[f][0][str(x[f])], self.veross[f][1][str(x[f])]
            p0, p1 = p0 * l0, p1 * l1
            passos.append((f, x[f], p1 / (p0 + p1), l1 / l0))
        return passos

    def predict_proba(self, df):
        return np.array([[self.detalhar(r)["posteriori"][c] for c in self.classes]
                         for r in df[self.features].to_dict("records")])

    def predict(self, df):
        return np.array(self.classes)[self.predict_proba(df).argmax(1)]


# --------------------------------------------------------------------------- #
# 3. TREINO E AVALIAÇÃO
# --------------------------------------------------------------------------- #
def metricas(y, yp, proba):
    return {"acuracia": accuracy_score(y, yp), "precisao": precision_score(y, yp),
            "recall": recall_score(y, yp), "f1": f1_score(y, yp), "auc": roc_auc_score(y, proba),
            "matriz_confusao": confusion_matrix(y, yp).tolist()}


def _ajustar(treino):
    """Treina os três modelos em um conjunto de treino."""
    bayes = BayesManual(BAYES_FEATURES).fit(treino)
    # Padronização (z-score): necessária p/ Regressão Logística (escalas diferentes)
    scaler = StandardScaler().fit(treino[ML_FEATURES])
    arvore = DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42)
    arvore.fit(treino[ML_FEATURES], treino["Survived"])          # árvore não precisa de escala
    logreg = LogisticRegression(max_iter=1000).fit(scaler.transform(treino[ML_FEATURES]),
                                                   treino["Survived"])
    return bayes, arvore, logreg, scaler


def _probas(modelos, dados):
    bayes, arvore, logreg, scaler = modelos
    return {"Naive Bayes (manual)": bayes.predict_proba(dados)[:, 1],
            "Árvore de Decisão": arvore.predict_proba(dados[ML_FEATURES])[:, 1],
            "Regressão Logística": logreg.predict_proba(scaler.transform(dados[ML_FEATURES]))[:, 1]}


def treinar(df):
    treino, teste = train_test_split(df, test_size=0.25, random_state=42, stratify=df["Survived"])
    y_te = teste["Survived"].to_numpy()
    modelos = _ajustar(treino)
    bayes, arvore, logreg, scaler = modelos

    probas = _probas(modelos, teste)
    preds = {k: (p >= 0.5).astype(int) for k, p in probas.items()}
    resultados = {k: metricas(y_te, preds[k], probas[k]) for k in probas}
    roc = {k: dict(zip(["fpr", "tpr"], roc_curve(y_te, p)[:2])) for k, p in probas.items()}

    # Concordância entre os três métodos no conjunto de teste
    P = np.vstack(list(preds.values()))
    todos = (P == P[0]).all(axis=0)
    voto = (P.sum(axis=0) >= 2).astype(int)
    concordancia = {"todos_concordam": float(todos.mean()),
                    "acerto_quando_concordam": float((P[0][todos] == y_te[todos]).mean()),
                    "acerto_quando_discordam": float((voto[~todos] == y_te[~todos]).mean()),
                    "acuracia_voto_maioria": float((voto == y_te).mean())}

    extras = {
        "importancia_arvore": dict(zip(ML_FEATURES, arvore.feature_importances_.round(4).tolist())),
        "coef_logreg": dict(zip(ML_FEATURES, logreg.coef_[0].round(4).tolist())),
        "n_treino": len(treino), "n_teste": len(teste), "concordancia": concordancia,
    }
    return {"bayes": bayes, "arvore": arvore, "logreg": logreg, "scaler": scaler,
            "resultados": resultados, "roc": roc, "extras": extras}


def validacao_cruzada(df, k=5):
    """Validação cruzada estratificada (k dobras): mede a estabilidade dos modelos."""
    linhas = []
    for i, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=42)
                                 .split(df, df["Survived"]), 1):
        treino, teste = df.iloc[tr], df.iloc[te]
        for nome, p in _probas(_ajustar(treino), teste).items():
            yp = (p >= 0.5).astype(int)
            linhas.append({"Dobra": i, "Modelo": nome,
                           "Acurácia": accuracy_score(teste["Survived"], yp),
                           "F1": f1_score(teste["Survived"], yp),
                           "AUC": roc_auc_score(teste["Survived"], p)})
    return pd.DataFrame(linhas)


def carregar_tudo():
    log = []
    df = limpar(pd.read_csv(RAW), log)
    return df, log, treinar(df)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df, log, m = carregar_tudo()
    df.to_csv(CLEAN, index=False)
    print("\n".join(log))
    print("\nPrioris (treino):", {k: round(v, 4) for k, v in m["bayes"].priori.items()})
    ex = {"Sex": "female", "Pclass": 1, "AgeGroup": "Adulto (31-45)", "FamilyGroup": "Pequena (2-4)",
          "Embarked": "C", "FareBand": "Alta"}
    print("Exemplo Bayes:", {k: round(v, 4) for k, v in m["bayes"].detalhar(ex)["posteriori"].items()})
    for nome, r in m["resultados"].items():
        print(f"{nome:22s} acc={r['acuracia']:.3f} prec={r['precisao']:.3f} rec={r['recall']:.3f} "
              f"f1={r['f1']:.3f} auc={r['auc']:.3f} cm={r['matriz_confusao']}")
    print("Concordância:", {k: round(v, 3) for k, v in m["extras"]["concordancia"].items()})
    cv = validacao_cruzada(df)
    resumo_cv = cv.groupby("Modelo")[["Acurácia", "F1", "AUC"]].agg(["mean", "std"]).round(3)
    print("\nValidação cruzada (5 dobras):\n", resumo_cv)
    json.dump({"log": log, "resultados": m["resultados"], "extras": m["extras"],
               "priori": {str(k): v for k, v in m["bayes"].priori.items()},
               "validacao_cruzada": cv.groupby("Modelo")[["Acurácia", "F1", "AUC"]].mean().round(4).to_dict("index")},
              open(OUT / "resultados.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
