import json
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sentence_transformers import SentenceTransformer, util

print("Caricamento modelli in corso... (potrebbe richiedere qualche secondo)")

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def carica_json(js_file):
    try:
        with open(js_file, 'r', encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        return {}

def costruisci_dizionario(regole):
    dizionario = {}

    def aggiungi_voce(forma, categoria, info):
        forma = forma.lower().strip()
        if forma not in dizionario:
            dizionario[forma] = []
        dizionario[forma].append({"categoria": categoria, "info": info})

    for regola in regole.get("declinazioni", []):
        suffisso = regola["condizioni"]["suffisso"]
        aggiungi_voce(suffisso, "declinazione", {
            "declinazione": regola.get("declinazione", "N/D"),
            "casi": regola.get("casi_possibili"),
            "numero": regola["condizioni"].get("numero", "N/D"),
            "genere": regola["condizioni"].get("genere", "N/D")
        })

    for gruppo in regole.get("verbi", []):
        tempo_modo = gruppo["tempo_modo"]
        for mappatura in gruppo.get("mappature", []):
            aggiungi_voce(mappatura["latino"], "verbi", {
                "tempo_modo": tempo_modo,
                "italiano": mappatura["italiano"]
            })

    categorie_semplici = {
        "pronomi_personali": "pronome_personale",
        "aggettivi/pronomiPossessivi": "agg_pro_possessivo",
        "dimostrativi_e_indefiniti": "dimostrativo_indefinito",
        "articoli_e_preposizioni_da_latino_volgare": "articolo_preposizione"
    }

    for chiave_json, nome_categoria in categorie_semplici.items():
        for blocco in regole.get(chiave_json, []):
            for forma_lat, trad_ita in blocco.items():
                for variante in forma_lat.split(","):
                    aggiungi_voce(variante.strip(), nome_categoria, {"traduzione": trad_ita})

    return dizionario

def formatta_vocabolario_extra(dati_json_lista):
    vocabolario_formattato = {}

    if not isinstance(dati_json_lista, list):
        return vocabolario_formattato

    for elemento in dati_json_lista:
        parola_completa = elemento.get("parola", "")
        parola_base = parola_completa.split(",")[0].strip().lower()
        significato = elemento.get("significato", "")
        sinonimi = elemento.get("sinonimi", [])
        tutti_sinonimi = [significato] + sinonimi

        if parola_base:
            vocabolario_formattato[parola_base] = tutti_sinonimi

    return vocabolario_formattato

# --- 2. ----------------------------------------------------------------------------------------------------------
def analizza_morfologia(parola, dizionario):
    parola = parola.lower().strip()
    risultati = dizionario.get(parola, [])

    if not risultati:
        for suffisso, valori in dizionario.items():
            if parola.endswith(suffisso):
                for elemento in valori:
                    risultati.append({**elemento, "_suffisso": suffisso})

    return risultati

def stampa_morfologia(parola, risultati):
    if not risultati:
        print(f"  Nessuna informazione morfologica trovata per '{parola}'.")
        return

    print(f"\n[Morfologia di '{parola}']")
    for r in risultati:
        cat = r["categoria"]
        info = r["info"]
        suff = r.get("_suffisso", parola)

        if cat == "declinazione":
            print(f"  - Declinazione {info['declinazione']} | Suffisso: '-{suff}' | Casi: {info['casi']} | Genere: {info['genere']}")
        elif cat == "verbi":
            print(f"  - Verbo | Desinenza: '-{suff}' → '{info['italiano']}' ({info['tempo_modo']})")
        else:
            print(f"  - {cat.replace('_', ' ').title()}: '{parola}' → '{info['traduzione']}'")

# --- 3.----------------------------------------------------------------------------------------------------------
def calcola_similarita(parola_lat, parola_ita):
    embeddings = model.encode([parola_lat, parola_ita])
    sim = util.cos_sim(embeddings[0], embeddings[1]).item()
    return round(sim, 4)


def trova_sinonimi_e_analizza(parola, vocab_extra):
    sinonimi = []
    print(f"\n[Semantica di '{parola}']")

    if parola in vocab_extra:
        sinonimi.extend(vocab_extra[parola])
        print(f"  - Sinonimi trovati nel dizionario locale: {', '.join(vocab_extra[parola])}")
    else:
        print("  - Nessun sinonimo trovato nel file JSON. Analisi semantica saltata.")
        return 0.0

    miglior_traduzione = sinonimi[0]
    score = calcola_similarita(parola, miglior_traduzione)

    print(f"  - Similarità tra '{parola}' e '{miglior_traduzione}': {score}")
    if score >= 0.7:
        print("  - Esito: Corrispondenza semantica FORTE.")
    elif score >= 0.4:
        print("  - Esito: Corrispondenza semantica MODERATA.")
    else:
        print("  - Esito: Corrispondenza semantica DEBOLE.")

    return score

# --- 4. ----------------------------------------------------------------------------------------------------------
def calcola_ttr(lista_parole):
    if not lista_parole:
        return 0.0
    tipi_unici = set([p.lower() for p in lista_parole])
    return round(len(tipi_unici) / len(lista_parole), 3)


def mostra_grafico(memoria_analisi):
    if not memoria_analisi:
        print("LatinBot: Non ci sono dati da mostrare. Analizza qualche parola prima!")
        return

    parole = [d['parola'] for d in memoria_analisi]
    posizioni = list(range(1, len(parole) + 1))
    punteggi = [d['similarita'] for d in memoria_analisi]
    colori = ['green' if p >= 0.7 else 'orange' if p >= 0.4 else 'red' for p in punteggi]

    plt.figure(figsize=(10, 6))
    plt.scatter(posizioni, punteggi, c=colori, s=100, alpha=0.7, edgecolors='black')

    for pos, punt, parola in zip(posizioni, punteggi, parole):
        plt.annotate(parola, (pos, punt), textcoords="offset points", xytext=(0, 10), ha='center')

    ttr = calcola_ttr(parole)
    plt.title(f"Analisi Semantica\nRicchezza Lessicale (TTR): {ttr}", fontsize=14)
    plt.xlabel("Numero di ricerche effettuate", fontsize=12)
    plt.ylabel("Similarità Semantica (0.0 - 1.0)", fontsize=12)
    plt.ylim(-0.1, 1.1)
    plt.xticks(posizioni)
    plt.grid(True, linestyle='--', alpha=0.6)

    legenda = [
        Line2D([0], [0], marker='o', color='w', label='Forte (>=0.7)', markerfacecolor='green', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Media (0.4-0.7)', markerfacecolor='orange', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Debole (<0.4)', markerfacecolor='red', markersize=10),
    ]
    plt.legend(handles=legenda, loc='lower right')
    plt.tight_layout()
    plt.show()

# --- 5.----------------------------------------------------------------------------------------------------------
def avvia_bot(dizionario_morfologico, vocab_extra):

    print("BENVENUTO IN LATIN_BOT ")
    print("Analizzo morfologia, calcolo similarità e genero grafici.")
    print("Scrivi 'aiuto' per la lista dei comandi o 'esci' per chiudere.")


    memoria_analisi = []

    while True:
        comando = input("Tu: ").lower().strip()

        if comando in ["esci", "quit", "no", "addio"]:
            print("LatinBot: okay ciao!")
            break

        elif comando == "aiuto":
            print("LatinBot: Comandi disponibili:")
            print("  - analizza [parola] : Mostra morfologia, sinonimi e semantica.")
            print("  - grafico           : Mostra il grafico delle parole analizzate.")
            print("  - ttr               : Mostra l'indice di ricchezza lessicale attuale.")

        elif comando.startswith("analizza"):
            inizia = comando.split(maxsplit=1)
            if len(inizia) < 2:
                print("LatinBot: Specifica una parola! Esempio: 'analizza rosa'.")
                continue

            parola = inizia[1].strip()
            print(f"LatinBot: Elaborazione di '{parola}'...")

            # 1. -----------------------------------------------------------------
            risultati_morf = analizza_morfologia(parola, dizionario_morfologico)
            stampa_morfologia(parola, risultati_morf)

            # 2. -----------------------------------------------------------------
            score_similarita = trova_sinonimi_e_analizza(parola, vocab_extra)

            # 3. -----------------------------------------------------------------
            if score_similarita >= 0:
                memoria_analisi.append({"parola": parola, "similarita": score_similarita})

        elif comando in ["grafico", "mostra"]:
            print("LatinBot: Preparazione del grafico...")
            mostra_grafico(memoria_analisi)

        elif comando in ["ttr", "ricchezza"]:
            parole_analizzate = [d['parola'] for d in memoria_analisi]
            ttr = calcola_ttr(parole_analizzate)
            print(f"LatinBot: Indice TTR (Ricchezza Lessicale) attuale: {ttr}")

        else:
            print("LatinBot: Non ho capito. Scrivi 'aiuto' per vedere i comandi.")

# --- AVVIO DEL PROGRAMMA ---
if __name__ == "__main__":
    regole_json = carica_json("regole_lat_ita.json")
    dizionario_morf = costruisci_dizionario(regole_json)
    dati_vocabolario_grezzi = carica_json("mini_vocabolario_lat_ita.json")
    vocabolario_formattato = formatta_vocabolario_extra(dati_vocabolario_grezzi)
    avvia_bot(dizionario_morf, vocabolario_formattato)