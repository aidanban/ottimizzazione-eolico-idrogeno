# =====================================================================
# modello.py - Il modello di ottimizzazione di Baumhof et al. (2023)
# Parco eolico + elettrolizzatore a 3 stati (acceso / standby / spento)
# + serbatoio di idrogeno.
#
# Il modello e' scritto in gurobipy come a lezione (21/10, 28/10, 03/11):
#   insiemi e parametri -> addVars -> setObjective -> una addConstrs per
#   famiglia di vincoli (V1-V14), con il name uguale all'etichetta
#   del vincolo.
# Solver: Gurobi se c'e' la licenza; altrimenti HiGHS (gratuito).
# Per HiGHS una piccola classe (ModelloHiGHS) offre gli STESSI comandi
# di gurobipy, cosi' il modello e' scritto una volta sola.
# =====================================================================
import time
import pandas as pd
import highspy

try:                                   # Gurobi potrebbe non essere installato
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = None

BINARIA, CONTINUA = "B", "C"           # gli stessi codici di GRB.BINARY e GRB.CONTINUOUS

# Valori di partenza dei parametri (quelli dell'articolo).
PARAMETRI_ARTICOLO = {
    "taglia_eolico_MW": 104.5,       # potenza del parco eolico
    "taglia_elettrolizzatore_MW": 52.25,
    "prezzo_idrogeno_EUR_kg": 2.10,
    "tariffa_rete_EUR_MWh": 15.06,   # costo in piu' sull'elettricita' comprata
    "costo_avvio_EUR_MW": 50.0,      # costo di un avviamento, per MW di taglia
    "ore_serbatoio": 24,             # il serbatoio contiene 24 ore di produzione piena
    "ore_domanda_giornaliera": 4,    # ogni giorno vanno consegnate 4 ore di produzione piena
}


# ---------------------------------------------------------------------
# HiGHS con i comandi di gurobipy (solo quelli che servono qui).
# ---------------------------------------------------------------------
class ModelloHiGHS:
    def __init__(self, nome):
        self.h = highspy.Highs()
        self.h.setOptionValue("output_flag", False)        # niente messaggi del solver
        self.nome = nome

    def addVars(self, indici, lb=0.0, ub=highspy.kHighsInf, vtype=CONTINUA, name=""):
        tipo = highspy.HighsVarType.kInteger if vtype == BINARIA else highspy.HighsVarType.kContinuous
        if vtype == BINARIA:
            ub = min(ub, 1.0)
        return {i: self.h.addVariable(lb=lb, ub=ub, type=tipo, name=f"{name}[{i}]") for i in indici}

    def addConstr(self, vincolo, name=""):
        return self.h.addConstr(vincolo, name=name)

    def addConstrs(self, generatore, name=""):
        return [self.h.addConstr(v, name=f"{name}[{k}]") for k, v in enumerate(generatore, 1)]

    def setObjective(self, espressione, senso):
        self._obiettivo, self._senso = espressione, senso

    def optimize(self):
        inizio = time.time()
        if self._senso == "max":
            self.h.maximize(self._obiettivo)
        else:
            self.h.minimize(self._obiettivo)
        self.Runtime = time.time() - inizio


def _quicksum(m):
    """La funzione di somma del solver: gp.quicksum per Gurobi, qsum per HiGHS."""
    return m.h.qsum if isinstance(m, ModelloHiGHS) else gp.quicksum


# ---------------------------------------------------------------------
# IL MODELLO (forma implicita): vincoli V1-V14
# ---------------------------------------------------------------------
def costruisci_modello(m, dati, par, s0=0.0, spento_all_inizio=False, s_fine=0.0,
                       rilassato=False, vincoli_branching=(), ore_per_giorno=24):
    """Scrive variabili, obiettivo e vincoli nel contenitore m.
    dati: tabella oraria con prezzo_EUR_MWh e fattore_capacita.
    s0: scorta iniziale nel serbatoio (kg), un DATO come in lezione 28/10.
    rilassato: True = rilassamento lineare (binarie continue tra 0 e 1).
    vincoli_branching: vincoli aggiunti dal branch and bound, per esempio
        [("y_on", 2, "<=", 0)] significa y_on[2] <= 0."""
    somma = _quicksum(m)
    N = len(dati)
    T = range(1, N + 1)                                  # insieme delle ore t = 1..|T|
    G = range(1, N // ore_per_giorno + 1)                # insieme dei giorni g
    ore_del_giorno = {g: range(ore_per_giorno * (g - 1) + 1, ore_per_giorno * g + 1) for g in G}

    # ---------------- parametri ----------------
    c = {t: dati["prezzo_EUR_MWh"].iloc[t - 1] for t in T}                         # prezzo energia (EUR/MWh)
    PW = {t: par["taglia_eolico_MW"] * dati["fattore_capacita"].iloc[t - 1] for t in T}  # eolico disponibile (MW)
    K = par["taglia_elettrolizzatore_MW"]       # capacita' (potenza di targa) dell'elettrolizzatore (MW)
    Psb = 0.01 * K                              # consumo in standby (MW)
    Pmin = 0.15 * K                             # minimo tecnico (MW)
    a, b = 17.362, 9.66                         # retta di produzione: kg = a*MWh + b
    kc = 0.0012046                              # energia del compressore (MWh per kg)
    resa = 17.547                               # kg/MWh usati dall'articolo per le taglie
    KS = K * resa * par["ore_serbatoio"]        # capacita' del serbatoio (kg)
    D = K * resa * par["ore_domanda_giornaliera"] * ore_per_giorno / 24   # consegna minima per giorno (kg)
    Smax = K * resa                             # prelievo massimo dal serbatoio (kg/h)
    c_avv = par["costo_avvio_EUR_MW"] * K       # costo di set-up (avviamento da spento) (EUR)
    cH = par["prezzo_idrogeno_EUR_kg"]          # prezzo dell'idrogeno (EUR/kg)
    c_rete = par["tariffa_rete_EUR_MWh"]        # tariffa di rete sull'energia acquistata (EUR/MWh)
    TIPO = CONTINUA if rilassato else BINARIA

    # ---------------- variabili ----------------
    v = {}
    v["p_vend"] = m.addVars(T, lb=0, name="p_vend")       # energia venduta alla rete (MWh)
    v["p_acq"] = m.addVars(T, lb=0, name="p_acq")         # energia acquistata dalla rete (MWh)
    v["p_el"] = m.addVars(T, lb=0, name="p_el")           # energia all'elettrolizzatore (MWh)
    v["p_comp"] = m.addVars(T, lb=0, name="p_comp")       # energia al compressore (MWh)
    v["h"] = m.addVars(T, lb=0, name="h")                 # idrogeno prodotto (kg)
    v["h_dir"] = m.addVars(T, lb=0, name="h_dir")         # idrogeno consegnato subito (kg)
    v["s_in"] = m.addVars(T, lb=0, name="s_in")           # idrogeno messo nel serbatoio (kg)
    v["s_out"] = m.addVars(T, lb=0, ub=Smax, name="s_out")  # idrogeno prelevato dal serbatoio (kg)
    v["d"] = m.addVars(T, lb=0, name="d")                 # idrogeno consegnato al cliente (kg)
    v["s"] = m.addVars(T, lb=0, ub=KS, name="s")          # scorta nel serbatoio a fine ora (kg)
    v["y_on"] = m.addVars(T, vtype=TIPO, name="y_on")     # 1 se acceso
    v["y_sb"] = m.addVars(T, vtype=TIPO, name="y_sb")     # 1 se in standby
    v["y_off"] = m.addVars(T, vtype=TIPO, name="y_off")   # 1 se spento
    v["y_avv"] = m.addVars(T, vtype=TIPO, name="y_avv")   # 1 se in quell'ora si paga un avviamento
    p_vend, p_acq, p_el, p_comp = v["p_vend"], v["p_acq"], v["p_el"], v["p_comp"]
    h, h_dir, s_in, s_out, d, s = v["h"], v["h_dir"], v["s_in"], v["s_out"], v["d"], v["s"]
    y_on, y_sb, y_off, y_avv = v["y_on"], v["y_sb"], v["y_off"], v["y_avv"]

    # ---------------- funzione obiettivo (profitto, da massimizzare) ----------------
    m.setObjective(somma(c[t] * p_vend[t] + cH * d[t] - (c[t] + c_rete) * p_acq[t] - c_avv * y_avv[t]
                         for t in T), "max" if isinstance(m, ModelloHiGHS) else GRB.MAXIMIZE)

    # ---------------- vincoli (V1-V14) ----------------
    m.addConstrs((p_vend[t] == PW[t] + p_acq[t] - p_el[t] - p_comp[t] for t in T), name="V1_bilancio_elettrico")
    m.addConstrs((p_acq[t] <= Psb * y_sb[t] for t in T), name="V2_acquisto_solo_standby")
    m.addConstrs((p_el[t] <= K * y_on[t] + Psb * y_sb[t] for t in T), name="V3_capacita_bigM")
    m.addConstrs((p_el[t] >= Pmin * y_on[t] + Psb * y_sb[t] for t in T), name="V4_minimo_tecnico")
    m.addConstrs((y_on[t] + y_sb[t] + y_off[t] == 1 for t in T), name="V5_un_solo_stato")
    m.addConstrs((y_sb[t] + y_off[t - 1] <= 1 for t in T if t > 1), name="V6_niente_standby_da_spento")
    m.addConstrs((y_avv[t] >= y_on[t] - y_on[t - 1] - y_sb[t - 1] for t in T if t > 1), name="V7_avviamento")
    m.addConstrs((h[t] == a * (p_el[t] - Psb * y_sb[t]) + b * y_on[t] for t in T), name="V8_produzione_idrogeno")
    m.addConstrs((h[t] == h_dir[t] + s_in[t] for t in T), name="V9_ripartizione_idrogeno")
    m.addConstrs((d[t] == h_dir[t] + s_out[t] for t in T), name="V10_consegna")
    m.addConstrs((p_comp[t] == kc * s_in[t] for t in T), name="V11_compressore")
    m.addConstrs(((s0 if t == 1 else s[t - 1]) + s_in[t] - s_out[t] == s[t] for t in T),
                 name="V12_bilancio_serbatoio")           # come il bilancio delle scorte (28/10)
    m.addConstrs((somma(d[t] for t in ore_del_giorno[g]) >= D for g in G), name="V13_consegna_giornaliera")
    m.addConstr(s[N] >= s_fine, name="V14_scorta_finale")
    if spento_all_inizio:                                 # l'ora prima dell'orizzonte era spento
        m.addConstr(y_sb[1] == 0, name="V6_niente_standby_da_spento[1]")
        m.addConstr(y_avv[1] >= y_on[1], name="V7_avviamento[1]")
    for nome, t, segno, valore in vincoli_branching:      # vincoli aggiunti dal branch and bound
        if segno == "<=":
            m.addConstr(v[nome][t] <= valore, name=f"branch_{nome}[{t}]")
        else:
            m.addConstr(v[nome][t] >= valore, name=f"branch_{nome}[{t}]")
    return v, dict(T=T, c=c, PW=PW, cH=cH, c_rete=c_rete, c_avv=c_avv, D=D, KS=KS, Smax=Smax,
                   K=K, Psb=Psb, Pmin=Pmin, a=a, b=b, kc=kc)


# ---------------------------------------------------------------------
# I due contenitori: Gurobi (come a lezione) oppure HiGHS
# ---------------------------------------------------------------------
_AMBIENTE_GUROBI = None


def _modello_gurobi(tempo_max_s):
    global _AMBIENTE_GUROBI
    if gp is None:
        raise RuntimeError("la libreria gurobipy non e' installata")
    if _AMBIENTE_GUROBI is None:
        amb = gp.Env(empty=True)
        amb.setParam("OutputFlag", 0)          # niente messaggi del solver a schermo
        amb.start()                            # qui Gurobi legge la licenza
        _AMBIENTE_GUROBI = amb
    m = gp.Model("baumhof", env=_AMBIENTE_GUROBI)
    m.Params.TimeLimit = tempo_max_s           # come a lezione (21/10, 3.4)
    m.Params.MIPGap = 1e-4                     # ci fermiamo a 0,01% dall'ottimo
    return m


def _modello_highs(tempo_max_s):
    m = ModelloHiGHS("baumhof")
    m.h.setOptionValue("time_limit", float(tempo_max_s))
    m.h.setOptionValue("mip_rel_gap", 1e-4)
    m.h.setOptionValue("mip_heuristic_effort", 0.3)   # piu' tempo alle euristiche
    return m


def _leggi(m, variabili):
    """Valori delle variabili nella soluzione trovata (.X in gurobipy)."""
    if isinstance(m, ModelloHiGHS):
        return list(m.h.vals(list(variabili.values())))
    if m.SolCount == 0:
        return [0.0] * len(variabili)
    return [x.X for x in variabili.values()]


def _esito(m, intero):
    """Si legge lo stato PRIMA dei numeri (lezione 21/10, sez. 6):
    Status -> SolCount -> ObjVal e ObjBound -> MIPGap, NodeCount, Runtime."""
    if isinstance(m, ModelloHiGHS):
        info = m.h.getInfo()
        stato = m.h.modelStatusToString(m.h.getModelStatus())
        trovata = info.primal_solution_status == 2
        return {"solver": f"HiGHS {m.h.version()}", "stato_solver": stato,
                "soluzione_trovata": trovata,
                "valore_obiettivo_EUR": info.objective_function_value if trovata else float("nan"),
                "gap": info.mip_gap if intero else 0.0,
                "limite_superiore_EUR": info.mip_dual_bound if intero else info.objective_function_value,
                "nodi": int(info.mip_node_count) if intero else 0, "tempo_s": m.Runtime}
    stati = {GRB.OPTIMAL: "Optimal", GRB.INFEASIBLE: "Infeasible",
             GRB.INF_OR_UNBD: "Infeasible", GRB.TIME_LIMIT: "Time limit reached"}
    trovata = m.SolCount > 0
    esito = {"solver": f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}",
             "stato_solver": stati.get(m.Status, f"codice Gurobi {m.Status}"),
             "soluzione_trovata": trovata,
             "valore_obiettivo_EUR": m.ObjVal if trovata else float("nan"),
             "gap": (m.MIPGap if intero else 0.0) if trovata else float("inf"),
             "limite_superiore_EUR": (m.ObjBound if intero else m.ObjVal) if trovata else float("nan"),
             "nodi": int(m.NodeCount) if intero else 0, "tempo_s": m.Runtime}
    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):     # come a lezione: si cerca l'IIS
        try:
            m.computeIIS()
            esito["vincoli_in_conflitto"] = [k.ConstrName for k in m.getConstrs() if k.IISConstr]
        except gp.GurobiError:
            pass
    return esito


def ottimizza(dati, par=PARAMETRI_ARTICOLO, tempo_max_s=300,
              livello_iniziale=0.0, spento_all_inizio=False, livello_finale_min=0.0,
              solver="auto", rilassato=False, vincoli_branching=(), ore_per_giorno=24,
              file_lp=None):
    """Riceve una tabella con le colonne prezzo_EUR_MWh e fattore_capacita
    (una riga per ora) e restituisce (tabella oraria dei risultati, KPI).
    livello_iniziale: kg nel serbatoio all'inizio (s0, di solito 0 = vuoto).
    spento_all_inizio: True se l'ora prima dell'inizio la macchina era spenta.
    livello_finale_min: kg che devono restare nel serbatoio alla fine.
    solver: "auto" = Gurobi se c'e' la licenza, altrimenti HiGHS;
            "gurobi" = solo Gurobi; "highs" = solo HiGHS.
    rilassato: True = rilassamento lineare (serve per il bound e il B&B).
    file_lp: se dato (solo Gurobi), scrive il modello esteso, come m.write a lezione."""
    if ore_per_giorno == 24:
        dati = dati.iloc[:len(dati) - len(dati) % 24]          # teniamo solo giorni interi
    argomenti = dict(dati=dati, par=par, tempo_max_s=tempo_max_s, s0=livello_iniziale,
                     spento_all_inizio=spento_all_inizio, s_fine=livello_finale_min,
                     rilassato=rilassato, vincoli_branching=vincoli_branching,
                     ore_per_giorno=ore_per_giorno, file_lp=file_lp)
    if solver == "highs":
        return _risolvi(_modello_highs, **argomenti)
    try:
        return _risolvi(_modello_gurobi, **argomenti)
    except Exception as errore:        # gurobipy assente, licenza mancante o troppo piccola
        if solver == "gurobi":
            raise
        ris, kpi = _risolvi(_modello_highs, **argomenti)
        kpi["avviso_solver"] = f"Gurobi non disponibile ({str(errore) or type(errore).__name__}): usato HiGHS."
        return ris, kpi


def _risolvi(crea_contenitore, dati, par, tempo_max_s, s0, spento_all_inizio, s_fine,
             rilassato, vincoli_branching, ore_per_giorno, file_lp):
    m = crea_contenitore(tempo_max_s)                    # gp.Model(...) come a lezione
    v, p = costruisci_modello(m, dati, par, s0, spento_all_inizio, s_fine,
                              rilassato, vincoli_branching, ore_per_giorno)
    if file_lp and not isinstance(m, ModelloHiGHS):
        m.write(file_lp)                                 # modello esteso, da controllare riga per riga
    m.optimize()
    if isinstance(m, ModelloHiGHS):                      # dimensione del modello
        n_var, n_vinc = m.h.getNumCol(), m.h.getNumRow()
    else:
        n_var, n_vinc = m.NumVars, m.NumConstrs

    # ---------------- risultati ----------------
    leggi = {nome: _leggi(m, var) for nome, var in v.items()}
    T = list(p["T"])
    ris = pd.DataFrame({
        "ora": T,
        "prezzo_EUR_MWh": [p["c"][t] for t in T],
        "vento_MW": [p["PW"][t] for t in T],
        "venduta_MWh": leggi["p_vend"],
        "comprata_MWh": leggi["p_acq"],
        "elettrolizzatore_MW": leggi["p_el"],
        "compressore_MW": leggi["p_comp"],
        "idrogeno_prodotto_kg": leggi["h"],
        "idrogeno_consegnato_kg": leggi["d"],
        "serbatoio_kg": leggi["s"],
    })
    for nome, colonna in [("y_on", "acceso"), ("y_sb", "standby"), ("y_off", "spento"), ("y_avv", "riaccensione")]:
        ris[colonna] = leggi[nome] if rilassato else [round(x) for x in leggi[nome]]
    if not rilassato:
        ris["stato"] = ris.apply(lambda r: "acceso" if r.acceso else ("standby" if r.standby else "spento"), axis=1)
        # Avviamenti contati dagli stati (spento -> acceso), come nel vincolo V7. Se il costo di avviamento
        # e' zero, y_avv non e' spinta a 0 dall'obiettivo e potrebbe valere 1 senza un vero avviamento.
        prima_on = ris.acceso.shift(1, fill_value=0)
        prima_sb = ris.standby.shift(1, fill_value=0 if spento_all_inizio else 1)
        ris["riaccensione"] = ((ris.acceso == 1) & (prima_on == 0) & (prima_sb == 0)).astype(int)
    cH, c_rete, c_avv = p["cH"], p["c_rete"], p["c_avv"]
    ricavo_el = (ris.prezzo_EUR_MWh * ris.venduta_MWh).sum()
    ricavo_h2 = cH * ris.idrogeno_consegnato_kg.sum()
    costo_acq = ((ris.prezzo_EUR_MWh + c_rete) * ris.comprata_MWh).sum()
    costo_avv = c_avv * ris.riaccensione.sum()
    esito = _esito(m, intero=not rilassato)
    kpi = {
        **esito,
        "ottimo_garantito": esito["stato_solver"] == "Optimal",
        "profitto_EUR": ricavo_el + ricavo_h2 - costo_acq - costo_avv,
        "ricavo_elettricita_EUR": ricavo_el,
        "ricavo_idrogeno_EUR": ricavo_h2,
        "costo_acquisti_EUR": costo_acq,
        "costo_riaccensioni_EUR": costo_avv,
        "idrogeno_kg": ris.idrogeno_consegnato_kg.sum(),
        "ore_acceso": int(round(ris.acceso.sum())),
        "ore_standby": int(round(ris.standby.sum())),
        "ore_spento": int(round(ris.spento.sum())),
        "riaccensioni": int(round(ris.riaccensione.sum())),
        "domanda_minima_kg": p["D"] * len(range(1, len(T) // ore_per_giorno + 1)),
        "variabili": n_var,
        "variabili_binarie": 0 if rilassato else 4 * len(T),
        "vincoli": n_vinc,
    }
    return ris, kpi
