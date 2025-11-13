import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from keras.models import load_model
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

# --- Configurazione pagina
st.set_page_config(page_title="📈 Stock Predictor", layout="wide")
st.title("📊 Stock Price Prediction with LSTM")

# --- Input utente
ticker = st.text_input("Inserisci ticker (es. AAPL, MSFT, TSLA):", "AAPL")

if st.button("Scarica e Analizza"):
    # --- Scarica dati storici
    df = yf.download(ticker, start="2015-01-01", end=datetime.now())
    if df.empty:
        st.error("❌ Nessun dato trovato per il ticker inserito.")
        st.stop()

    st.subheader(f"Dati storici per {ticker}")
    st.dataframe(df.tail())

    # --- Grafico storico
    st.subheader("Andamento storico del prezzo di chiusura")
    st.line_chart(df["Close"])

    # --- Caricamento modello e scaler
    model = load_model("model/lstm_model.h5")   # ✅ percorso corretto per Docker
    scaler = joblib.load("model/scaler.pkl")

    # --- Prepara dati
    data = df[['Close']].values
    scaled_data = scaler.transform(data)

    # Ultimi 60 giorni per iniziare la predizione
    last_60 = scaled_data[-60:]
    current_input = last_60.reshape(1, 60, 1)

    # --- Previsione dei prossimi 60 giorni
    preds = []
    for _ in range(60):
        pred = model.predict(current_input, verbose=0)
        pred_value = pred[0][0]               # scalare
        preds.append(pred_value)
        # Aggiorna input con il nuovo valore predetto
        current_input = np.append(current_input[:, 1:, :], [[[pred_value]]], axis=1)

    # --- Ritorna alla scala originale
    future_predictions = scaler.inverse_transform(np.array(preds).reshape(-1, 1))

    # --- Crea date future (solo giorni lavorativi)
    last_date = df.index[-1]
    future_dates = pd.date_range(last_date, periods=61, freq='B')[1:]
    future_df = pd.DataFrame(future_predictions, index=future_dates, columns=['Future_Predictions'])

    # --- Grafico finale
    st.subheader("📅 Predizione dei prossimi 60 giorni")
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df['Close'][-180:], label='Prezzo Storico (ultimi 6 mesi)')
    ax.plot(future_df['Future_Predictions'], label='Previsione Futuro (60 giorni)', linestyle='dashed', color='red')
    ax.set_xlabel("Data")
    ax.set_ylabel("Prezzo USD ($)")
    ax.legend()
    st.pyplot(fig)
