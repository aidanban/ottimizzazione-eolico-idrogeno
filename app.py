# =====================================================================
# app.py - Applicazione web per la programmazione ottimale di un impianto
# eolico-elettrolizzatore (modello MILP di Baumhof et al., 2023).
# Si apre con un doppio clic su AVVIA_APP.bat (cartella superiore).
#
# Struttura della pagina:
#   barra laterale: dati, parametri, solver (comuni a tutte le schede)
#   schede: Guida | Ottimizzazione | Previsione dei prezzi |
#           Confronto Danimarca-Italia | Prezzo di pareggio
# =====================================================================
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from modello import ottimizza, PARAMETRI_ARTICOLO
from previsione import prevedi, effetto_sulle_decisioni

alt.data_transformers.disable_max_rows()           # i grafici annuali hanno 8760 punti
st.set_page_config(page_title="Ottimizzazione eolico-elettrolizzatore", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem}</style>", unsafe_allow_html=True)

ROSA, LILLA, PRUGNA, GRIGIO = "#D9A3BA", "#9C86C9", "#A0567E", "#DAD4E2"
RESA = 17.547                                       # kg di idrogeno per MWh a piena potenza
FILE = {"Danimarca 2019 · prima settimana": "dati/dati_2019_settimana1.csv",
        "Danimarca 2019 · anno intero": "dati/dati_2019_anno.csv",
        "Italia 2025 · zona Calabria · anno intero": "dati/dati_italia_2025_calabria.csv"}


def eur(x): return f"{x:,.0f} €".replace(",", ".")
def kg(x): return f"{x:,.0f} kg".replace(",", ".")
def num(x, d=2): return f"{x:,.{d}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


@st.cache_data
def leggi(percorso):
    return pd.read_csv(percorso)


# ============================ BARRA LATERALE ============================
st.sidebar.markdown("### 1 · Dati")
scelta = st.sidebar.selectbox("Caso di studio", list(FILE) + ["Carica un file CSV"])
if scelta in FILE:
    dati = leggi(FILE[scelta])
else:
    file = st.sidebar.file_uploader("File CSV orario", type="csv",
                                    help="Colonne richieste: prezzo_EUR_MWh, fattore_capacita (tra 0 e 1). "
                                         "Un modello di file si scarica dalla scheda Guida.")
    if file is None:
        dati = None
    else:
        # sep=None riconosce da solo il separatore: virgola oppure punto e virgola (Excel in italiano)
        try:
            dati = pd.read_csv(file, sep=None, engine="python")
        except Exception:
            dati = pd.DataFrame()
        dati.columns = [str(c).strip() for c in dati.columns]
        for c in ("prezzo_EUR_MWh", "fattore_capacita"):
            if c in dati.columns and not pd.api.types.is_numeric_dtype(dati[c]):        # numeri scritti con la virgola decimale
                dati[c] = pd.to_numeric(dati[c].astype(str).str.replace(",", "."), errors="coerce")
        mancanti = {"prezzo_EUR_MWh", "fattore_capacita"} - set(dati.columns)
        if dati.empty:
            st.sidebar.error("Il file è vuoto o non è una tabella CSV leggibile. Scarica il file di esempio dalla scheda Guida.")
            dati = None
        elif mancanti:
            st.sidebar.error("Nel file mancano le colonne: " + ", ".join(sorted(mancanti)))
            dati = None
        elif dati[["prezzo_EUR_MWh", "fattore_capacita"]].isna().any().any():
            st.sidebar.error("Il file contiene celle vuote o valori non numerici nelle colonne prezzo_EUR_MWh e fattore_capacita.")
            dati = None
        elif not dati["fattore_capacita"].between(0, 1).all():
            st.sidebar.error("Il fattore di capacità deve essere compreso tra 0 e 1.")
            dati = None
        elif len(dati) < 24:
            st.sidebar.error("Servono almeno 24 ore di dati.")
            dati = None
if dati is not None:
    if "ora" not in dati.columns:
        dati.insert(0, "ora", range(1, len(dati) + 1))
    giorni = len(dati) // 24
    st.sidebar.caption(f"{len(dati)} ore · {giorni} {'giorno intero' if giorni == 1 else 'giorni interi'} · "
                       f"prezzo medio {num(dati.prezzo_EUR_MWh.mean(), 1)} €/MWh")
    if len(dati) % 24:
        st.sidebar.warning(f"Il modello usa solo giorni interi: le ultime {len(dati) % 24} ore del file non vengono considerate.")

st.sidebar.markdown("### 2 · Parametri")
par = dict(PARAMETRI_ARTICOLO)
par["prezzo_idrogeno_EUR_kg"] = st.sidebar.number_input("Prezzo dell'idrogeno (€/kg)", 0.0, 20.0, par["prezzo_idrogeno_EUR_kg"], 0.1)
par["ore_domanda_giornaliera"] = st.sidebar.number_input("Fornitura minima giornaliera (ore a piena potenza)", 0.0, 24.0, float(par["ore_domanda_giornaliera"]), 0.5,
                                                         help="4 ore a piena potenza corrispondono a circa 3,7 t di idrogeno al giorno.")
with st.sidebar.expander("Impianto e costi"):
    par["taglia_eolico_MW"] = st.number_input("Potenza del parco eolico (MW)", 1.0, 1000.0, par["taglia_eolico_MW"])
    par["taglia_elettrolizzatore_MW"] = st.number_input("Potenza dell'elettrolizzatore (MW)", 1.0, 1000.0, par["taglia_elettrolizzatore_MW"])
    par["costo_avvio_EUR_MW"] = st.number_input("Costo di avviamento (€ per MW)", 0.0, 1000.0, par["costo_avvio_EUR_MW"])
    par["tariffa_rete_EUR_MWh"] = st.number_input("Tariffa sugli acquisti dalla rete (€/MWh)", 0.0, 100.0, par["tariffa_rete_EUR_MWh"])
serbatoio_pieno = st.sidebar.toggle("Serbatoio pieno a inizio e fine periodo",
                                    value=scelta.startswith("Italia"),
                                    help="Necessario per il caso italiano: in alcuni giorni il vento non basta "
                                         "a garantire la fornitura minima partendo dal serbatoio vuoto.")

st.sidebar.markdown("### 3 · Solver")
scelta_solver = st.sidebar.radio("Solver", ["Gurobi (HiGHS se manca la licenza)", "HiGHS"], label_visibility="collapsed")
solver = "auto" if scelta_solver.startswith("Gurobi") else "highs"
minuti = st.sidebar.slider("Tempo massimo di calcolo (minuti)", 1, 15, 7,
                           help="Sui dati annuali il solver può fermarsi al limite di tempo: "
                                "l'app riporta allora il gap rispetto al limite superiore.")


# ================================ TITOLO ================================
st.title("Programmazione ottimale di un impianto eolico–elettrolizzatore")
st.markdown("Piano orario che ripartisce l'energia del vento tra **vendita sul mercato elettrico** e "
            "**produzione di idrogeno**, a massimo profitto, mediante il modello MILP di Baumhof et al. (2023).")
schede = st.tabs(["Guida", "Ottimizzazione", "Previsione dei prezzi", "Confronto Danimarca–Italia", "Prezzo di pareggio"])


# ================================ GUIDA =================================
with schede[0]:
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**1 · Scegli i dati**")
        st.caption("Nella barra a sinistra: un caso di studio oppure un tuo file CSV con prezzi e vento orari.")
    with c2.container(border=True):
        st.markdown("**2 · Controlla i parametri**")
        st.caption("I valori di partenza sono quelli dell'articolo. Si possono modificare liberamente.")
    with c3.container(border=True):
        st.markdown("**3 · Premi «Ottimizza»**")
        st.caption("Nella scheda Ottimizzazione: piano orario, indicatori e grafici, esportabili in CSV.")

    st.subheader("Il modello di ottimizzazione")
    st.markdown("Per ogni ora *t* il modello decide quanta energia vendere, quanta destinarne all'elettrolizzatore, "
                "in quale **stato** tenere la macchina (acceso, standby, spento) e quanto idrogeno immagazzinare. "
                "Gli stati sono variabili **binarie**: il problema è di programmazione lineare intera mista (MILP).")
    st.latex(r"\max \sum_{t\in T}\Big[c_t\,p^{vend}_t + c_H\,d_t - (c_t + c^{rete})\,p^{acq}_t - c^{avv}\,y^{avv}_t\Big]")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown("**Bilancio elettrico**")
        st.latex(r"p^{vend}_t = P^W_t + p^{acq}_t - p^{el}_t - p^{comp}_t")
        st.markdown("**Capacità (big-M) e minimo tecnico**")
        st.latex(r"P^{min} y^{on}_t + P^{sb} y^{sb}_t \le p^{el}_t \le K\,y^{on}_t + P^{sb} y^{sb}_t")
        st.markdown("**Un solo stato per ora; avviamento come costo di set-up**")
        st.latex(r"y^{on}_t + y^{sb}_t + y^{off}_t = 1 \qquad y^{avv}_t \ge y^{on}_t - y^{on}_{t-1} - y^{sb}_{t-1}")
    with f2:
        st.markdown("**Produzione linearizzata**")
        st.latex(r"h_t = a\,(p^{el}_t - P^{sb} y^{sb}_t) + b\,y^{on}_t")
        st.markdown("**Bilancio del serbatoio (scorte)**")
        st.latex(r"s_t = s_{t-1} + s^{in}_t - s^{out}_t")
        st.markdown("**Fornitura minima giornaliera**")
        st.latex(r"\sum_{t \in g} d_t \ge D \qquad \forall g \in G")

    st.subheader("Indicatori")
    st.markdown(
        "- **Profitto**: ricavi da elettricità e idrogeno, meno acquisti dalla rete e costi di avviamento.\n"
        "- **Gap**: distanza tra il piano trovato e il limite superiore del solver; 0% significa ottimo certificato.\n"
        "- **Ore per stato** e **avviamenti**: come viene gestito l'elettrolizzatore.\n"
        "- **Prezzo di pareggio**: prezzo dell'idrogeno oltre il quale produrlo rende più che vendere l'energia.")

    st.subheader("Formato del file CSV")
    st.markdown("Una riga per ogni ora, con le colonne `prezzo_EUR_MWh` (prezzo dell'energia) e "
                "`fattore_capacita` (produzione eolica divisa per la potenza installata, tra 0 e 1).")
    modello_csv = leggi(FILE["Danimarca 2019 · prima settimana"]).head(48)
    st.download_button("Scarica un file di esempio (48 ore)", modello_csv.to_csv(index=False).encode("utf-8"),
                       "modello_dati.csv", "text/csv")


# ============================ OTTIMIZZAZIONE ============================
def grafici_piano(ris):
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    dominio = [int(ris.ora.min()), int(ris.ora.max()) + 1]
    asse_x = alt.X("ora:Q", title="Ora", scale=alt.Scale(domain=dominio, nice=False))
    energia = ris.melt(id_vars="ora", value_vars=["elettrolizzatore_MW", "venduta_MWh"], var_name="uso", value_name="MW")
    energia["uso"] = energia["uso"].map({"elettrolizzatore_MW": "All'elettrolizzatore", "venduta_MWh": "Venduta alla rete"})
    a = (alt.Chart(energia).mark_area(interpolate="step-after", opacity=0.9)
         .encode(x=asse_x, y=alt.Y("MW:Q", stack=True, title="MW"),
                 color=alt.Color("uso:N", scale=alt.Scale(range=[LILLA, ROSA]), title=None),
                 tooltip=["ora", "uso", alt.Tooltip("MW:Q", format=".1f")])
         .properties(height=210, title="Ripartizione dell'energia eolica").add_params(zoom))
    b = (alt.Chart(ris).mark_line(color=PRUGNA, strokeWidth=1.4, interpolate="step-after")
         .encode(x=asse_x, y=alt.Y("prezzo_EUR_MWh:Q", title="€/MWh"), tooltip=["ora", "prezzo_EUR_MWh"])
         .properties(height=140, title="Prezzo dell'energia").add_params(zoom))
    stati = ris.assign(fine=ris.ora + 1)
    c = (alt.Chart(stati).mark_rect()
         .encode(x=asse_x, x2="fine:Q", y=alt.value(0), y2=alt.value(26),
                 color=alt.Color("stato:N", scale=alt.Scale(domain=["acceso", "standby", "spento"],
                                                           range=[PRUGNA, LILLA, GRIGIO]), title=None),
                 tooltip=["ora", "stato"])
         .properties(height=26, title="Stato dell'elettrolizzatore (variabili binarie)").add_params(zoom))
    d = (alt.Chart(ris).mark_area(color=LILLA, opacity=0.55, line={"color": LILLA})
         .encode(x=asse_x, y=alt.Y("serbatoio_kg:Q", title="kg", axis=alt.Axis(labelExpr="replace(format(datum.value, ','), ',', '.')")), tooltip=["ora", "serbatoio_kg"])
         .properties(height=140, title="Idrogeno nel serbatoio").add_params(zoom))
    return (alt.vconcat(a, b, c, d, spacing=18).resolve_scale(color="independent")
            .configure_view(strokeWidth=0).configure_axis(gridColor="#EEE8F2", labelFontSize=11, titleFontSize=11)
            .configure_title(fontSize=13, anchor="start").configure_legend(orient="top", labelFontSize=12))


with schede[1]:
    if dati is None:
        st.info("Carica un file CSV dalla barra laterale per iniziare.")
    else:
        sinistra, destra = st.columns([3, 1])
        sinistra.markdown(f"**Dati:** {scelta} · {len(dati) // 24} giorni · prezzo dell'idrogeno "
                          f"{num(par['prezzo_idrogeno_EUR_kg'])} €/kg")
        if len(dati) > 24 * 31:
            sinistra.caption(f"Problema di grandi dimensioni: il calcolo può richiedere fino a {minuti} minuti.")
        if destra.button("Ottimizza", type="primary", width="stretch"):
            with st.spinner("Risoluzione del modello in corso…"):
                CS = par["taglia_elettrolizzatore_MW"] * RESA * par["ore_serbatoio"]
                livello = CS if serbatoio_pieno else 0.0
                ris, kpi = ottimizza(dati, par, tempo_max_s=60 * minuti, livello_iniziale=livello,
                                     livello_finale_min=livello, solver=solver)
            st.session_state["piano"] = (ris, kpi, scelta, dict(par))

        if "piano" not in st.session_state:
            st.info("Premi **Ottimizza** per calcolare il piano orario.")
        else:
            ris, kpi, scelta_usata, par_usati = st.session_state["piano"]
            if scelta_usata != scelta or par_usati != par:
                st.warning("Dati o parametri sono cambiati: premi di nuovo **Ottimizza** per aggiornare il piano.")
            if "avviso_solver" in kpi:
                st.caption("Gurobi non è disponibile su questo computer (o la licenza è ridotta): il calcolo è stato svolto con HiGHS.")
            if kpi["stato_solver"] == "Infeasible":
                D = par_usati["ore_domanda_giornaliera"] * (17.362 * par_usati["taglia_elettrolizzatore_MW"] + 9.66)
                st.error(f"Il problema è **inammissibile**: in almeno un giorno non si riesce a produrre la fornitura minima "
                         f"di {kg(D)} al giorno, con il vento disponibile e la potenza dell'elettrolizzatore. "
                         "Riduci la fornitura minima, aumenta la potenza del parco eolico oppure attiva "
                         "«Serbatoio pieno a inizio e fine periodo».")
            elif not kpi["soluzione_trovata"]:
                st.error("Nel tempo disponibile il solver non ha trovato un piano ammissibile. Aumenta il tempo massimo.")
            else:
                with st.container(border=True):
                    st.markdown("**Esito della risoluzione**")
                    e1, e2, e3, e4, e5 = st.columns(5)
                    certificato = kpi["stato_solver"] == "Optimal"
                    e1.metric("Stato", "Ottimo" if certificato else "Interrotto",
                              help="Ottimo: il solver ha dimostrato che non esiste un piano migliore (gap 0%). "
                                   "Interrotto: raggiunto il tempo massimo, il piano è ammissibile e il gap ne misura la distanza dall'ottimo.")
                    e2.metric("Gap di ottimalità", f"{num(100 * kpi['gap'])}%",
                              help="Distanza relativa tra il piano trovato e il limite superiore dimostrato dal solver.")
                    e3.metric("Limite superiore", eur(kpi["limite_superiore_EUR"]),
                              help="Nessun piano ammissibile può superare questo profitto.")
                    e4.metric("Nodi del branch and bound", f"{kpi['nodi']:,}".replace(",", "."))
                    e5.metric("Tempo", f"{num(kpi['tempo_s'], 1)} s")
                    st.caption(f"{kpi['solver']} · dimensione del modello: {kpi['variabili']:,} variabili "
                               f"({kpi['variabili_binarie']:,} binarie) e {kpi['vincoli']:,} vincoli".replace(",", "."))

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Profitto", eur(kpi["profitto_EUR"]),
                          help="Ricavi da elettricità e idrogeno, meno acquisti dalla rete e costi di avviamento.")
                k2.metric("Idrogeno consegnato", kg(kpi["idrogeno_kg"]),
                          f"minimo richiesto {kg(kpi['domanda_minima_kg'])}", delta_color="off")
                ricavi = kpi["ricavo_elettricita_EUR"] + kpi["ricavo_idrogeno_EUR"]
                k3.metric("Quota di ricavo dall'idrogeno", f"{kpi['ricavo_idrogeno_EUR'] / ricavi:.0%}" if ricavi > 0 else "—",
                          help="Ricavo dall'idrogeno diviso per i ricavi totali (non definita se i ricavi totali non sono positivi).")
                k4.metric("Avviamenti", kpi["riaccensioni"], help="Passaggi da spento ad acceso, ciascuno con un costo di set-up.")
                k5, k6, k7, k8 = st.columns(4)
                k5.metric("Ore in produzione", kpi["ore_acceso"])
                k6.metric("Ore in standby", kpi["ore_standby"])
                k7.metric("Ore spento", kpi["ore_spento"])
                pareggio = ris.prezzo_EUR_MWh.mean() / ((17.362 * par_usati["taglia_elettrolizzatore_MW"] + 9.66)
                                                       / par_usati["taglia_elettrolizzatore_MW"])
                k8.metric("Prezzo di pareggio dell'idrogeno", f"{num(pareggio)} €/kg",
                          help="Prezzo medio dell'energia diviso per la resa a piena potenza: oltre questo prezzo "
                               "conviene produrre idrogeno invece di vendere l'energia.")

                st.altair_chart(grafici_piano(ris), width="stretch")
                st.caption("Trascina o usa la rotella del mouse sui grafici per ingrandire un periodo.")
                with st.expander("Tabella oraria completa"):
                    st.dataframe(ris, hide_index=True, width="stretch")
                st.download_button("Scarica il piano (CSV)", ris.to_csv(index=False).encode("utf-8"),
                                   "piano_ottimo.csv", "text/csv")


# ========================== PREVISIONE DEI PREZZI ==========================
with schede[2]:
    st.markdown("Nella realtà i prezzi del giorno successivo **non sono noti** quando si decide il piano. "
                "Questa analisi stima i prezzi con tre metodi e misura quanto profitto si perde decidendo con i "
                "prezzi previsti invece che con quelli reali (*predict, then optimize*).")
    with st.container(border=True):
        st.markdown("**Impostazione**")
        st.markdown("- Dati: Danimarca 2019 · addestramento gennaio–giugno, test luglio–dicembre (split temporale)\n"
                    "- Metodi: **persistenza** (domani come oggi), **OLS**, **Ridge** con α scelto in validazione temporale\n"
                    "- Decisioni: 184 ottimizzazioni giornaliere per ciascun metodo, profitto valutato con i prezzi reali")
    if st.button("Esegui l'analisi (circa 1 minuto)", type="primary"):
        anno = leggi(FILE["Danimarca 2019 · anno intero"])
        barra = st.progress(0.0, "Addestramento dei modelli di previsione…")
        tabella, metriche, alpha = prevedi(anno)
        try:
            perdite, soglia = effetto_sulle_decisioni(anno, tabella, par, solver,
                                                      avanzamento=lambda f, testo: barra.progress(f, testo))
            st.session_state["previsione"] = (tabella, metriche, alpha, perdite, soglia)
        except ValueError as e:
            st.session_state.pop("previsione", None)
            st.error(f"Analisi interrotta: {e}. Con questi parametri il problema è inammissibile: "
                     "riduci la fornitura minima o aumenta la potenza del parco eolico.")
        barra.empty()
    if "previsione" in st.session_state:
        tabella, metriche, alpha, perdite, soglia = st.session_state["previsione"]
        st.markdown("**Qualità della previsione (periodo di test)**")
        st.dataframe(metriche.style.format({c: (lambda v: num(v)) for c in metriche.columns if c != "Metodo"}),
                     hide_index=True, width="stretch")
        st.caption(f"α di Ridge scelto in validazione temporale: {alpha:g}. MAE, RMSE e MAPE: più bassi è meglio; "
                   "R²: più vicino a 1 è meglio.")
        st.markdown("**Effetto sulle decisioni**")
        st.dataframe(perdite.style.format({"Profitto reale (€)": lambda v: num(v, 0), "Perdita (€)": lambda v: num(v, 0),
                                           "Perdita (%)": lambda v: num(v), "Ore dalla parte giusta della soglia (%)": lambda v: num(v, 1)}),
                     hide_index=True, width="stretch")
        st.caption(f"Soglia di convenienza: {num(soglia, 1)} €/MWh. Per decidere conta se il prezzo è sopra o "
                   "sotto la soglia, più del suo valore esatto.")
        settimana = st.slider("Settimana del periodo di test da visualizzare", 1, len(tabella) // 168, 1)
        vista = tabella.iloc[168 * (settimana - 1): 168 * settimana].melt(
            id_vars="ora", value_vars=["Prezzo reale", "Persistenza", "Ridge"], var_name="Serie", value_name="€/MWh")
        grafico = (alt.Chart(vista).mark_line(strokeWidth=1.6)
                   .encode(x=alt.X("ora:Q", title="Ora dell'anno"), y=alt.Y("€/MWh:Q"),
                           color=alt.Color("Serie:N", scale=alt.Scale(domain=["Prezzo reale", "Persistenza", "Ridge"],
                                                                      range=["#262626", LILLA, PRUGNA]), title=None),
                           strokeDash=alt.condition(alt.datum.Serie == "Persistenza", alt.value([4, 3]), alt.value([1, 0])))
                   .properties(height=300))
        regola = alt.Chart(pd.DataFrame({"y": [soglia]})).mark_rule(color=ROSA, strokeDash=[6, 4]).encode(y=alt.Y("y:Q", title="€/MWh"))
        st.altair_chart((grafico + regola).configure_legend(orient="top"), width="stretch")


# ======================= CONFRONTO DANIMARCA-ITALIA =======================
with schede[3]:
    dk, it = leggi(FILE["Danimarca 2019 · anno intero"]), leggi(FILE["Italia 2025 · zona Calabria · anno intero"])
    soglia = 17.362 * par["prezzo_idrogeno_EUR_kg"]
    def statistiche(d):
        return {"Prezzo medio dell'energia (€/MWh)": d.prezzo_EUR_MWh.mean(),
                "Ore con prezzo negativo (%)": 100 * (d.prezzo_EUR_MWh < 0).mean(),
                f"Ore sotto la soglia di {num(soglia, 1)} €/MWh (%)": 100 * (d.prezzo_EUR_MWh < soglia).mean(),
                "Fattore di capacità eolico medio (%)": 100 * d.fattore_capacita.mean(),
                "Prezzo di pareggio dell'idrogeno (€/kg)": d.prezzo_EUR_MWh.mean() / RESA}
    confronto = pd.DataFrame({"Danimarca 2019": statistiche(dk), "Italia 2025 (Calabria)": statistiche(it)})
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("**Indicatori dei dati**")
        st.dataframe(confronto.style.format(lambda v: num(v, 1)), width="stretch")
        st.caption("Fonti: prezzi zonali MGP del GME (Italia) e prezzi day-ahead (Danimarca); produzione eolica "
                   "tramite Energy-Charts (Fraunhofer ISE). Per il piano ottimo annuale scegli il caso italiano "
                   "nella barra laterale e premi Ottimizza.")
    with c2:
        curve = pd.concat([pd.DataFrame({"Quota di ore (%)": np.linspace(0, 100, len(d)),
                                         "€/MWh": np.sort(d.prezzo_EUR_MWh.to_numpy())[::-1], "Paese": nome})
                           for nome, d in [("Danimarca 2019", dk), ("Italia 2025", it)]])
        linee = (alt.Chart(curve).mark_line(strokeWidth=2)
                 .encode(x="Quota di ore (%):Q", y=alt.Y("€/MWh:Q", title="€/MWh"),
                         color=alt.Color("Paese:N", scale=alt.Scale(range=[LILLA, PRUGNA]), title=None))
                 .properties(height=320, title="Curva di durata dei prezzi"))
        regola = alt.Chart(pd.DataFrame({"y": [soglia]})).mark_rule(color=ROSA, strokeDash=[6, 4]).encode(y=alt.Y("y:Q", title="€/MWh"))
        st.altair_chart((linee + regola).configure_legend(orient="top"), width="stretch")
        st.caption("La linea tratteggiata è la soglia di convenienza: sotto di essa produrre idrogeno rende più che vendere l'energia.")


# =========================== PREZZO DI PAREGGIO ===========================
with schede[4]:
    if dati is None:
        st.info("Carica un file CSV dalla barra laterale per iniziare.")
    else:
        resa_piena = (17.362 * par["taglia_elettrolizzatore_MW"] + 9.66) / par["taglia_elettrolizzatore_MW"]
        pareggio = dati.prezzo_EUR_MWh.mean() / resa_piena
        c1, c2 = st.columns([1, 2])
        with c1:
            with st.container(border=True):
                st.metric("Prezzo di pareggio stimato", f"{num(pareggio)} €/kg")
                st.caption(f"Prezzo medio dell'energia ({num(dati.prezzo_EUR_MWh.mean(), 1)} €/MWh) diviso per la resa "
                           f"a piena potenza ({num(resa_piena)} kg/MWh). Dati: {scelta}.")
        with c2:
            prezzi = np.round(np.arange(0, 12.01, 0.25), 2)
            quota = pd.DataFrame({"Prezzo dell'idrogeno (€/kg)": prezzi,
                                  "Ore convenienti (%)": [100 * (dati.prezzo_EUR_MWh < 17.362 * p).mean() for p in prezzi]})
            curva = (alt.Chart(quota).mark_area(color=ROSA, opacity=0.6, line={"color": PRUGNA})
                     .encode(x="Prezzo dell'idrogeno (€/kg):Q", y="Ore convenienti (%):Q")
                     .properties(height=230, title="Quota di ore in cui produrre idrogeno rende più che vendere l'energia"))
            st.altair_chart(curva, width="stretch")

        st.markdown("**Verifica con l'ottimizzazione**")
        st.caption("Il modello viene risolto per ogni prezzo dell'idrogeno scelto, sui dati selezionati nella barra laterale.")
        v1, v2, v3 = st.columns([2, 1, 1])
        scelti = v1.multiselect("Prezzi dell'idrogeno da provare (€/kg)", [2.1, 3, 4, 5, 6, 7, 8, 10], [2.1, 4, 6, 8],
                                format_func=lambda p: f"{num(p)} €/kg")
        sec = v2.number_input("Secondi per prezzo", 10, 900, 120 if len(dati) > 24 * 31 else 20)
        v3.markdown(f"<br>Durata massima: circa {len(scelti) * sec / 60:.0f} min", unsafe_allow_html=True)
        if st.button("Esegui la verifica", type="primary", disabled=not scelti):
            CS = par["taglia_elettrolizzatore_MW"] * RESA * par["ore_serbatoio"]
            livello = CS if serbatoio_pieno else 0.0
            righe, saltati, barra = [], [], st.progress(0.0)
            for i, ph in enumerate(sorted(scelti)):
                barra.progress(i / len(scelti), f"Prezzo {num(ph)} €/kg…")
                p_i = dict(par, prezzo_idrogeno_EUR_kg=ph)
                r, k = ottimizza(dati, p_i, tempo_max_s=sec, livello_iniziale=livello, livello_finale_min=livello, solver=solver)
                if not k["soluzione_trovata"]:
                    saltati.append(num(ph))
                    continue
                righe.append({"Prezzo idrogeno (€/kg)": ph, "Profitto (€)": k["profitto_EUR"],
                              "Idrogeno oltre il minimo (t)": (k["idrogeno_kg"] - k["domanda_minima_kg"]) / 1000,
                              "Ore in produzione": k["ore_acceso"], "Gap (%)": 100 * k["gap"]})
            barra.empty()
            st.session_state["pareggio"] = pd.DataFrame(righe)
            st.session_state["pareggio_saltati"] = saltati
        if st.session_state.get("pareggio_saltati"):
            st.warning("Nessun piano ammissibile trovato per i prezzi (€/kg): " + ", ".join(st.session_state["pareggio_saltati"])
                       + ". Il problema è inammissibile con questi parametri oppure serve più tempo per prezzo.")
        if "pareggio" in st.session_state and len(st.session_state["pareggio"]):
            tab = st.session_state["pareggio"]
            st.write("")
            barre = (alt.Chart(tab.assign(Prezzo=tab["Prezzo idrogeno (€/kg)"].map(lambda v: f"{num(v)} €/kg"))).mark_bar(color=LILLA, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                     .encode(x=alt.X("Prezzo:N", sort=None, title="Prezzo dell'idrogeno", axis=alt.Axis(labelAngle=0)), y="Idrogeno oltre il minimo (t):Q",
                             tooltip=["Prezzo idrogeno (€/kg)", alt.Tooltip("Idrogeno oltre il minimo (t):Q", format=".0f")])
                     .properties(height=260, title="Idrogeno prodotto oltre la fornitura minima"))
            st.altair_chart(barre, width="stretch")
            st.dataframe(tab.style.format({"Prezzo idrogeno (€/kg)": lambda v: num(v), "Profitto (€)": lambda v: num(v, 0),
                                           "Idrogeno oltre il minimo (t)": lambda v: num(v, 0), "Gap (%)": lambda v: num(v)}),
                         hide_index=True, width="stretch")
