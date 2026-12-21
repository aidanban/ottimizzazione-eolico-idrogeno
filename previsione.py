# =====================================================================
# previsione.py - Previsione dei prezzi dell'elettricità con il machine
# learning e misura dell'effetto dell'errore di previsione sulle decisioni.
# Usato dalla scheda "Previsione dei prezzi" dell'app.
#
# Schema (lezioni sul machine learning):
#   1) caratteristiche note il giorno prima (prezzi di ieri e della
#      settimana scorsa, media di ieri, vento, ora, giorno);
#   2) split temporale: addestramento gennaio-giugno, test luglio-dicembre;
#   3) tre previsioni: persistenza ("domani come oggi"), OLS, Ridge
#      (alpha scelto con validazione temporale, TimeSeriesSplit);
#   4) metriche MAE, RMSE, MAPE, R2;
#   5) "predict, then optimize": ogni giorno si ottimizza con i prezzi
#      previsti e si valuta il profitto con i prezzi veri.
# =====================================================================
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from modello import ottimizza

INIZIO_TEST = 181 * 24                  # 1 luglio 2019: prima = addestramento, dopo = test


def _caratteristiche(prezzo, fc, t):
    """Indizi per prevedere il prezzo dell'ora t, tutti noti il giorno prima."""
    ora = t % 24                        # ora del giorno: 0..23
    giorno_sett = (t // 24) % 7         # giorno della settimana: 0..6
    inizio_ieri = t - ora - 24          # prima ora di ieri
    x = {"prezzo_ieri_stessa_ora": prezzo[t - 24],
         "prezzo_settimana_scorsa_stessa_ora": prezzo[t - 168],
         "media_prezzi_ieri": prezzo[inizio_ieri:inizio_ieri + 24].mean(),
         "vento_previsto": fc[t]}       # ipotesi: previsione del vento buona (dato reale)
    for k in range(1, 24):              # 23 colonne 0/1 per l'ora del giorno
        x[f"ora_{k}"] = 1.0 if ora == k else 0.0
    for k in range(1, 7):               # 6 colonne 0/1 per il giorno della settimana
        x[f"giorno_{k}"] = 1.0 if giorno_sett == k else 0.0
    return x


def prevedi(dati_anno):
    """Addestra i modelli e restituisce (previsioni sul test, metriche, alpha scelto)."""
    prezzo = dati_anno["prezzo_EUR_MWh"].to_numpy()
    fc = dati_anno["fattore_capacita"].to_numpy()
    ore_train, ore_test = range(168, INIZIO_TEST), range(INIZIO_TEST, len(prezzo))
    X_train = pd.DataFrame([_caratteristiche(prezzo, fc, t) for t in ore_train]); y_train = prezzo[list(ore_train)]
    X_test = pd.DataFrame([_caratteristiche(prezzo, fc, t) for t in ore_test]); y_test = prezzo[list(ore_test)]

    prev = {"Persistenza": X_test["prezzo_ieri_stessa_ora"].to_numpy()}
    prev["OLS"] = LinearRegression().fit(X_train, y_train).predict(X_test)
    griglia = {"ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]}
    ricerca = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), griglia,
                           cv=TimeSeriesSplit(n_splits=5), scoring="neg_mean_absolute_error").fit(X_train, y_train)
    prev["Ridge"] = ricerca.best_estimator_.predict(X_test)

    ok = np.abs(y_test) >= 5            # il MAPE non ha senso con prezzi vicini a zero
    metriche = pd.DataFrame([{
        "Metodo": nome,
        "MAE (€/MWh)": mean_absolute_error(y_test, p),
        "RMSE (€/MWh)": np.sqrt(mean_squared_error(y_test, p)),
        "MAPE (%) con |prezzo| ≥ 5": 100 * mean_absolute_percentage_error(y_test[ok], p[ok]),
        "R²": r2_score(y_test, p)} for nome, p in prev.items()])
    tabella = pd.DataFrame({"ora": list(ore_test), "Prezzo reale": y_test, **prev})
    return tabella, metriche, ricerca.best_params_["ridge__alpha"]


def effetto_sulle_decisioni(dati_anno, tabella, par, solver="auto", avanzamento=None):
    """Ogni giorno si decide il piano con i prezzi previsti e si incassa con quelli veri."""
    fc = dati_anno["fattore_capacita"].to_numpy()
    y_vero = tabella["Prezzo reale"].to_numpy()
    K = par["taglia_elettrolizzatore_MW"]

    def profitto_vero(piano, prezzi_veri):
        return ((prezzi_veri * piano.venduta_MWh).sum()
                + par["prezzo_idrogeno_EUR_kg"] * piano.idrogeno_consegnato_kg.sum()
                - ((prezzi_veri + par["tariffa_rete_EUR_MWh"]) * piano.comprata_MWh).sum()
                - par["costo_avvio_EUR_MW"] * K * piano.riaccensione.sum())

    casi = {"Informazione perfetta": y_vero, "Persistenza": tabella["Persistenza"].to_numpy(),
            "Ridge": tabella["Ridge"].to_numpy()}
    giorni = len(y_vero) // 24
    # Scorta di sicurezza: a fine giornata si cerca di lasciare nel serbatoio due giorni di fornitura minima,
    # cosi' un giorno con poco vento non rende inammissibile il giorno dopo. Se la scorta piena non e'
    # raggiungibile si prova con il 75%, 50%, 25% e infine senza scorta (orizzonte mobile con scorta "morbida").
    scorta = 2 * (17.362 * K + 9.66) * par["ore_domanda_giornaliera"]
    risultati, passo, totale_passi = {}, 0, len(casi) * giorni
    for nome, p in casi.items():
        livello, spento, totale = scorta, False, 0.0
        for g in range(giorni):
            ore = slice(24 * g, 24 * g + 24)
            giorno = pd.DataFrame({"prezzo_EUR_MWh": p[ore],
                                   "fattore_capacita": fc[INIZIO_TEST + 24 * g: INIZIO_TEST + 24 * g + 24]})
            for quota in (1.0, 0.75, 0.5, 0.25, 0.0):
                piano, esito = ottimizza(giorno, par, livello_iniziale=livello, spento_all_inizio=spento,
                                         livello_finale_min=quota * scorta, solver=solver)
                if esito["soluzione_trovata"]:
                    break
            if not esito["soluzione_trovata"]:           # giorno senza piano ammissibile: analisi non valida
                raise ValueError(f"nessun piano ammissibile per il giorno {g + 1} del periodo di test ({nome})")
            totale += profitto_vero(piano, y_vero[ore])
            livello = piano.serbatoio_kg.iloc[-1]        # il serbatoio passa al giorno dopo
            spento = piano.spento.iloc[-1] == 1          # e anche lo stato della macchina
            passo += 1
            if avanzamento:
                avanzamento(passo / totale_passi, f"{nome}: giorno {g + 1} di {giorni}")
        risultati[nome] = totale
    migliore = risultati["Informazione perfetta"]
    soglia = 17.362 * par["prezzo_idrogeno_EUR_kg"]
    righe = []
    for nome, v in risultati.items():
        p = casi[nome]
        righe.append({"Prezzi usati per decidere": nome, "Profitto reale (€)": v,
                      "Perdita (€)": migliore - v, "Perdita (%)": 100 * (migliore - v) / migliore,
                      "Ore dalla parte giusta della soglia (%)": 100 * np.mean((p > soglia) == (y_vero > soglia))})
    return pd.DataFrame(righe), soglia
