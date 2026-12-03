"""Carregamento em cache: o treino roda uma única vez por sessão do servidor (app leve)."""
import pandas as pd
import streamlit as st

from pipeline import RAW, limpar, treinar


@st.cache_resource(show_spinner="Preparando dados e treinando modelos...")
def carregar():
    bruto = pd.read_csv(RAW)
    log = []
    df = limpar(bruto, log)
    df["Situação"] = df["Survived"].map({0: "Não sobreviveu", 1: "Sobreviveu"})
    df["Sexo"] = df["Sex"].map({"female": "Feminino", "male": "Masculino"}).astype(str)
    df["Classe"] = df["Pclass"].astype(str) + "ª classe"
    df["Porto"] = df["Embarked"].map({"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}).astype(str)
    df = df.merge(bruto[["PassengerId", "Name"]], on="PassengerId")
    return {"bruto": bruto, "df": df, "log": log, "m": treinar(df)}
