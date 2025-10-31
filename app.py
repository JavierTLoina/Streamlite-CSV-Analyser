import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("Mi App de Analítica")

uploaded_file = st.file_uploader("Sube tu CSV aquí", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Datos cargados:")
    st.dataframe(df.head())
    
    df = df.dropna()

    x_col = st.selectbox("Selecciona la columna X", df.columns)
    y_col = st.selectbox("Selecciona la columna Y", df.columns)
    
    X = df[[x_col]]
    y = df[y_col]
    model = LinearRegression()
    model.fit(X, y)
    st.write(f"Coeficiente: {model.coef_[0]}, Intercepto: {model.intercept_}")
    
    plt.figure(figsize=(8,5))
    sns.scatterplot(x=x_col, y=y_col, data=df)
    plt.plot(df[x_col], model.predict(X), color='red')
    st.pyplot(plt)
