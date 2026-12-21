# Programmazione ottimale di un impianto eolico–elettrolizzatore

Applicazione web (Streamlit) del progetto d'esame di Ottimizzazione applicata ai sistemi per l'energia.
Modello MILP tratto da Baumhof et al., "Optimization of Hybrid Power Plants: When Is a Detailed
Electrolyzer Model Necessary?", IEEE PowerTech 2023.

- `app.py`: interfaccia (Guida, Ottimizzazione, Previsione dei prezzi, Confronto Danimarca–Italia, Prezzo di pareggio)
- `modello.py`: modello MILP; solver Gurobi se disponibile, altrimenti HiGHS
- `previsione.py`: previsione dei prezzi (persistenza, OLS, Ridge)
- `dati/`: casi di studio

Avvio locale: `pip install -r requirements.txt` e poi `streamlit run app.py`.
