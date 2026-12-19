# ============================================================
# 🌦️ JENA CLIMATE - APPLICATION STREAMLIT
# Prédiction de la température avec des modèles Deep Learning
# ============================================================

import io
import os
import tempfile

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Dense, Flatten, Conv1D, Dropout,
    MaxPooling1D, SimpleRNN, LSTM, GRU
)
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Jena Climate",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ Jena Climate")
st.markdown(
    "### Prévision de la température avec le Deep Learning"
)
st.write(
    "Cette application analyse les données météorologiques "
    "et compare plusieurs modèles de prédiction."
)


# ============================================================
# 2. PARAMÈTRES DU PROJET
# ============================================================

TARGET = "T (degC)"

# Variables supprimées comme dans le notebook
COLS_DROP = [
    "Tpot (K)",
    "Tdew (degC)",
    "VPact (mbar)",
    "VPmax (mbar)",
    "max. wv (m/s)"
]

# Une observation toutes les 6 lignes = environ une heure
SAMPLING_RATE = 6

# Historique utilisé : 5 jours
DAYS_PAST = 5
SEQUENCE_LENGTH = 24 * DAYS_PAST

# Prévision à 5 jours
FORECAST_OFFSET = SEQUENCE_LENGTH


# ============================================================
# 3. CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes):

    # Lecture du fichier CSV
    df = pd.read_csv(io.BytesIO(file_bytes))

    # Vérification des colonnes
    if "Date Time" not in df.columns or TARGET not in df.columns:
        raise ValueError(
            "Le fichier doit contenir les colonnes "
            "'Date Time' et 'T (degC)'."
        )

    # Conversion des dates
    df["Date Time"] = pd.to_datetime(
        df["Date Time"],
        format="mixed",
        errors="coerce"
    )

    # Suppression des dates invalides
    df = df.dropna(subset=["Date Time"])

    # Index temporel
    df = df.set_index("Date Time").sort_index()

    # Conversion des colonnes en valeurs numériques
    df = df.apply(pd.to_numeric, errors="coerce")

    # Suppression des colonnes inutiles si elles existent
    df = df.drop(
        columns=COLS_DROP,
        errors="ignore"
    )

    # Suppression des lignes incomplètes
    df = df.dropna()

    if len(df) < 1000:
        raise ValueError("Le fichier contient trop peu de données.")

    return df


# ============================================================
# 4. CRÉATION DES SÉQUENCES TEMPORELLES
# ============================================================

def create_sequences(data, target, sequence_length, offset, stride=3):
    """
    Crée des séquences de 120 heures (5 jours).
    La température cible est celle observée 5 jours après
    le début de chaque séquence.

    stride permet de limiter le nombre de séquences
    pour accélérer l'entraînement.
    """

    X, y = [], []

    # Indices utilisés pour construire chaque séquence
    positions = np.arange(sequence_length)

    for start in range(0, len(data) - offset, stride):

        # Vérifier que la cible existe
        target_index = start + offset

        if target_index >= len(target):
            break

        # Séquence de données passées
        sequence = data[
            start + positions
        ]

        X.append(sequence)
        y.append(target[target_index])

    return np.asarray(X, dtype=np.float32), np.asarray(
        y, dtype=np.float32
    )


# ============================================================
# 5. CONSTRUCTION DES DONNÉES TRAIN / VALIDATION / TEST
# ============================================================

def prepare_data(df):

    # Échantillonnage horaire
    df_hourly = df.iloc[::SAMPLING_RATE].copy()

    # Séparation des variables
    X = df_hourly.values.astype(np.float32)
    y = df_hourly[TARGET].values.astype(np.float32)

    # Découpage chronologique 60 % / 20 % / 20 %
    split_1 = int(len(X) * 0.60)
    split_2 = int(len(X) * 0.80)

    X_train = X[:split_1]
    X_val = X[split_1:split_2]
    X_test = X[split_2:]

    y_train = y[:split_1]
    y_val = y[split_1:split_2]
    y_test = y[split_2:]

    # Normalisation : paramètres calculés uniquement sur train
    minimum = X_train.min(axis=0)
    maximum = X_train.max(axis=0)

    # Éviter la division par zéro
    scale = maximum - minimum
    scale[scale == 0] = 1

    X_train_norm = (X_train - minimum) / scale
    X_val_norm = (X_val - minimum) / scale
    X_test_norm = (X_test - minimum) / scale

    # Création des séquences
    X_train_seq, y_train_seq = create_sequences(
        X_train_norm, y_train,
        SEQUENCE_LENGTH, FORECAST_OFFSET
    )

    X_val_seq, y_val_seq = create_sequences(
        X_val_norm, y_val,
        SEQUENCE_LENGTH, FORECAST_OFFSET
    )

    X_test_seq, y_test_seq = create_sequences(
        X_test_norm, y_test,
        SEQUENCE_LENGTH, FORECAST_OFFSET
    )

    if min(len(X_train_seq), len(X_val_seq), len(X_test_seq)) == 0:
        raise ValueError(
            "Pas assez de données pour créer les séquences. "
            "Vérifie ton fichier CSV."
        )

    return (
        X_train_seq, y_train_seq,
        X_val_seq, y_val_seq,
        X_test_seq, y_test_seq,
        minimum, scale,
        df_hourly.columns.tolist()
    )


# ============================================================
# 6. CRÉATION DES MODÈLES
# ============================================================

def create_model(model_name, input_shape):

    model = Sequential()
    model.add(Input(shape=input_shape))

    if model_name == "Neurone simple":

        model.add(Flatten())
        model.add(Dense(1, activation="linear"))

    elif model_name == "Réseau dense":

        model.add(Flatten())
        model.add(Dense(64, activation="sigmoid"))
        model.add(Dense(100, activation="relu"))
        model.add(Dense(100, activation="relu"))
        model.add(Dense(16, activation="relu"))
        model.add(Dense(1, activation="linear"))

    elif model_name == "CNN 1D":

        model.add(Conv1D(25, kernel_size=4, activation="relu"))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Conv1D(16, kernel_size=4, activation="relu"))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Dropout(0.3))
        model.add(Flatten())
        model.add(Dense(30, activation="relu"))
        model.add(Dense(30, activation="relu"))
        model.add(Dense(1, activation="linear"))

    elif model_name == "RNN":

        model.add(
            SimpleRNN(10, activation="relu", return_sequences=True)
        )
        model.add(SimpleRNN(10, activation="relu"))
        model.add(Dense(1, activation="linear"))

    elif model_name == "LSTM":

        model.add(
            LSTM(10, activation="relu", return_sequences=True)
        )
        model.add(LSTM(10, activation="relu"))
        model.add(Dense(1, activation="linear"))

    elif model_name == "GRU":

        model.add(
            GRU(10, activation="relu", return_sequences=True)
        )
        model.add(GRU(10, activation="relu"))
        model.add(Dense(1, activation="linear"))

    # Compilation du modèle
    model.compile(
        optimizer="adam",
        loss="mae",
        metrics=["mae"]
    )

    return model


# ============================================================
# 7. ENTRAÎNEMENT ET ÉVALUATION
# ============================================================

@st.cache_resource(show_spinner=False)
def train_models(file_bytes, epochs):

    # Chargement et préparation
    df = load_data(file_bytes)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        minimum, scale,
        columns
    ) = prepare_data(df)

    # Modèle naïf : température observée 24 heures avant
    # la date cible (baseline de comparaison)
    naive_predictions = []

    for i in range(len(X_test)):
        # La température historique correspond à 4 jours
        # après le début de la séquence.
        naive_predictions.append(
            X_test[i, -24, columns.index(TARGET)]
        )

    # La valeur naïve est ici une valeur normalisée.
    # On la reconvertit en degrés Celsius.
    target_index = columns.index(TARGET)
    naive_predictions = (
        np.asarray(naive_predictions) * scale[target_index]
        + minimum[target_index]
    )

    naive_mae = mean_absolute_error(
        y_test, naive_predictions
    )

    models = {}
    histories = {}
    results = {}
    predictions = {}

    model_names = [
        "Neurone simple",
        "Réseau dense",
        "CNN 1D",
        "RNN",
        "LSTM",
        "GRU"
    ]

    progress = st.progress(0)
    status = st.empty()

    for i, name in enumerate(model_names):

        status.write(f"Entraînement du modèle : **{name}**")

        # Création du modèle
        model = create_model(
            name,
            X_train.shape[1:]
        )

        # Arrêt anticipé si le modèle ne progresse plus
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True
        )

        # Entraînement
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=128,
            callbacks=[early_stop],
            verbose=0
        )

        # Prédictions
        y_pred = model.predict(
            X_test, verbose=0
        ).reshape(-1)

        # Calcul de la MAE
        mae = mean_absolute_error(
            y_test, y_pred
        )

        models[name] = model
        histories[name] = history
        predictions[name] = y_pred
        results[name] = mae

        progress.progress((i + 1) / len(model_names))

    status.success("Entraînement terminé !")

    # Ajout du modèle naïf
    results["Modèle naïf"] = naive_mae

    # Meilleur modèle selon la MAE
    best_name = min(
        results,
        key=results.get
    )

    return (
        df, models, histories, results,
        predictions, y_test, best_name
    )


# ============================================================
# 8. MENU LATÉRAL
# ============================================================

st.sidebar.title("🌦️ Navigation")

page = st.sidebar.radio(
    "Choisir une page",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Entraînement des modèles",
        "Prédictions",
        "Téléchargement"
    ],
    key="navigation"
)

st.sidebar.divider()

st.sidebar.subheader("📁 Importer les données")

uploaded_file = st.sidebar.file_uploader(
    "Fichier Jena Climate CSV",
    type=["csv"]
)

st.sidebar.caption(
    "Importe le fichier jena_climate_2009_2016.csv."
)

# Nombre d'époques
epochs = st.sidebar.slider(
    "Nombre d'époques",
    min_value=1,
    max_value=10,
    value=3
)


# ============================================================
# 9. PAGE D'ACCUEIL
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans Jena Climate 🌤️")

    st.write("""
    Cette application utilise le Deep Learning pour analyser
    les données météorologiques et prévoir la température.

    **Les modèles étudiés :**
    - Neurone simple
    - Réseau dense
    - CNN 1D
    - RNN
    - LSTM
    - GRU

    **Objectif :** prédire la température à partir des
    observations météorologiques des cinq jours précédents.
    """)

    st.info(
        "Pour commencer, importe ton fichier CSV dans "
        "la barre latérale."
    )

    st.markdown("### Comment utiliser l'application ?")
    st.write("1. Importe le fichier CSV.")
    st.write("2. Explore les données et les graphiques.")
    st.write("3. Lance l'entraînement des modèles.")
    st.write("4. Compare les performances et consulte les prédictions.")


# ============================================================
# 10. VÉRIFICATION DU FICHIER
# ============================================================

else:

    if uploaded_file is None:

        st.warning(
            "⚠️ Importe d'abord le fichier CSV depuis "
            "la barre latérale."
        )

    else:

        file_bytes = uploaded_file.getvalue()

        try:
            df = load_data(file_bytes)

            # ------------------------------------------------
            # PAGE EXPLORATION
            # ------------------------------------------------

            if page == "Exploration des données":

                st.header("📊 Exploration des données")

                col1, col2, col3 = st.columns(3)

                col1.metric("Nombre de lignes", f"{len(df):,}")
                col2.metric("Nombre de variables", len(df.columns))
                col3.metric(
                    "Température moyenne",
                    f"{df[TARGET].mean():.2f} °C"
                )

                st.subheader("Aperçu du dataset")
                st.dataframe(df.head(20), use_container_width=True)

                st.subheader("Informations statistiques")
                st.dataframe(
                    df.describe().T,
                    use_container_width=True
                )

                st.subheader("Valeurs manquantes")
                missing = df.isnull().sum()
                st.dataframe(
                    missing.rename("Valeurs manquantes"),
                    use_container_width=True
                )

                st.subheader("Période couverte")
                st.write(
                    f"Du **{df.index.min()}** au **{df.index.max()}**"
                )


            # ------------------------------------------------
            # PAGE VISUALISATIONS
            # ------------------------------------------------

            elif page == "Visualisations":

                st.header("📈 Visualisations")

                st.subheader("Évolution de la température")

                fig, ax = plt.subplots(figsize=(14, 5))
                df[TARGET].tail(7200).plot(ax=ax)
                ax.set_title("Température au cours du temps")
                ax.set_xlabel("Date")
                ax.set_ylabel("Température (°C)")
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("Distribution des températures")

                fig, ax = plt.subplots(figsize=(10, 4))
                sns.histplot(
                    df[TARGET],
                    bins=50,
                    kde=True,
                    ax=ax
                )
                ax.set_xlabel("Température (°C)")
                st.pyplot(fig)
                plt.close(fig)

                st.subheader("Matrice de corrélation")

                fig, ax = plt.subplots(figsize=(14, 8))
                sns.heatmap(
                    df.corr(numeric_only=True),
                    cmap="coolwarm",
                    center=0,
                    ax=ax
                )
                st.pyplot(fig)
                plt.close(fig)


            # ------------------------------------------------
            # PAGE ENTRAÎNEMENT
            # ------------------------------------------------

            elif page == "Entraînement des modèles":

                st.header("🤖 Entraînement et comparaison")

                st.write(
                    "Les modèles sont entraînés sur les données "
                    "chronologiques. L'entraînement peut prendre "
                    "plusieurs minutes."
                )

                if st.button(
                    "🚀 Lancer l'entraînement",
                    type="primary"
                ):

                    # Vider le cache pour relancer l'entraînement
                    train_models.clear()

                    with st.spinner(
                        "Entraînement des modèles en cours..."
                    ):

                        (
                            df_train,
                            models,
                            histories,
                            results,
                            predictions,
                            y_test,
                            best_name
                        ) = train_models(
                            file_bytes,
                            epochs
                        )

                    st.session_state["models"] = models
                    st.session_state["histories"] = histories
                    st.session_state["results"] = results
                    st.session_state["predictions"] = predictions
                    st.session_state["y_test"] = y_test
                    st.session_state["best_name"] = best_name

                    st.success("Entraînement terminé !")

                # Affichage des résultats enregistrés
                if "results" in st.session_state:

                    results = st.session_state["results"]

                    st.subheader("Performances des modèles")

                    results_df = pd.DataFrame(
                        list(results.items()),
                        columns=["Modèle", "MAE"]
                    ).sort_values("MAE")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    best_name = st.session_state["best_name"]

                    st.success(
                        f"Meilleur modèle : {best_name} "
                        f"(MAE : {results[best_name]:.3f} °C)"
                    )

                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.barplot(
                        data=results_df,
                        x="MAE",
                        y="Modèle",
                        ax=ax
                    )
                    ax.set_title("Comparaison des modèles (MAE)")
                    st.pyplot(fig)
                    plt.close(fig)

                    st.subheader("Courbes d'apprentissage")

                    histories = st.session_state["histories"]

                    selected_model = st.selectbox(
                        "Choisir un modèle",
                        list(histories.keys()),
                        key="history_model"
                    )

                    history = histories[selected_model]

                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(
                        history.history["loss"],
                        label="Entraînement"
                    )
                    ax.plot(
                        history.history["val_loss"],
                        label="Validation"
                    )
                    ax.set_title(
                        f"Évolution de la MAE - {selected_model}"
                    )
                    ax.set_xlabel("Époque")
                    ax.set_ylabel("MAE")
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)


            # ------------------------------------------------
            # PAGE PRÉDICTIONS
            # ------------------------------------------------

            elif page == "Prédictions":

                st.header("🌡️ Températures réelles et prédites")

                if "predictions" not in st.session_state:

                    st.warning(
                        "Lance d'abord l'entraînement des modèles."
                    )

                else:

                    models = st.session_state["models"]
                    predictions = st.session_state["predictions"]
                    y_test = st.session_state["y_test"]

                    selected_model = st.selectbox(
                        "Sélectionner un modèle",
                        list(models.keys()),
                        key="prediction_model"
                    )

                    y_pred = predictions[selected_model]

                    mae = mean_absolute_error(y_test, y_pred)

                    st.metric(
                        "Erreur absolue moyenne (MAE)",
                        f"{mae:.3f} °C"
                    )

                    # Affichage des 300 premières prédictions
                    fig, ax = plt.subplots(figsize=(14, 5))

                    ax.plot(
                        y_test[:300],
                        label="Températures réelles"
                    )
                    ax.plot(
                        y_pred[:300],
                        label="Températures prédites"
                    )

                    ax.set_title(
                        f"Prédictions - {selected_model}"
                    )
                    ax.set_xlabel("Observations")
                    ax.set_ylabel("Température (°C)")
                    ax.legend()

                    st.pyplot(fig)
                    plt.close(fig)

                    # Tableau des prédictions
                    prediction_df = pd.DataFrame({
                        "Température réelle": y_test,
                        "Température prédite": y_pred,
                        "Erreur": np.abs(y_test - y_pred)
                    })

                    st.subheader("Aperçu des prédictions")
                    st.dataframe(
                        prediction_df.head(30),
                        use_container_width=True
                    )

                    csv = prediction_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "📥 Télécharger les prédictions CSV",
                        data=csv,
                        file_name="jena_climate_predictions.csv",
                        mime="text/csv"
                    )


            # ------------------------------------------------
            # PAGE TÉLÉCHARGEMENT
            # ------------------------------------------------

            elif page == "Téléchargement":

                st.header("📥 Télécharger les résultats")

                if "models" not in st.session_state:

                    st.warning(
                        "Entraîne d'abord les modèles pour "
                        "pouvoir les télécharger."
                    )

                else:

                    models = st.session_state["models"]
                    results = st.session_state["results"]

                    selected_model = st.selectbox(
                        "Choisir le modèle à télécharger",
                        list(models.keys()),
                        key="download_model"
                    )

                    st.write(
                        f"MAE du modèle : "
                        f"**{results[selected_model]:.3f} °C**"
                    )

                    if st.button("Préparer le modèle"):

                        # Sauvegarde temporaire au format Keras
                        temp_path = os.path.join(
                            tempfile.gettempdir(),
                            "jena_climate_model.keras"
                        )

                        models[selected_model].save(temp_path)

                        with open(temp_path, "rb") as file:
                            model_bytes = file.read()

                        st.download_button(
                            "📥 Télécharger le modèle",
                            data=model_bytes,
                            file_name=f"{selected_model.replace(' ', '_')}.keras",
                            mime="application/octet-stream"
                        )

        except Exception as e:

            st.error(f"Une erreur est survenue : {e}")
            st.info(
                "Vérifie que ton fichier CSV est bien le "
                "dataset Jena Climate original."
            )