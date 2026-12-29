# fable_5 — Skyjo-Bot via Evolution Strategies (pure NumPy)

Kompletter Neuansatz, designt aus den Lektionen des One-Hot-Projekts.
Grundidee bleibt: **evolutionäres Training, nur NumPy** — aber Architektur,
Engine und Trainingsverfahren sind neu.

## Die zentrale Design-Entscheidung

**Exploration im Parameterraum (Evolution Strategies) statt im Aktionsraum
(epsilon-greedy).**

Im One-Hot-Projekt zeigte sich empirisch (zwei gescheiterte ε→0-Läufe):
Solange ε > 0 beenden Zufallszüge die Spiele — greedy Staller und greedy
Completer bekommen dieselbe Fitness, das entscheidende Signal ist *maskiert*.
Fährt man ε auf 0, kollabiert das Training, weil die Selektion nie
greedy-Completer aufgebaut hat.

ES löst das strukturell: Kandidaten sind Parameter-Perturbationen
`θ ± σ·ε`, jeder Kandidat spielt **deterministisch** (argmax). Die Fitness
misst exakt das Verhalten, das später deployt wird. Kein ε-Schedule, kein
Phasen-Curriculum, kein Phase-1-Refresh — eine Fitness von Anfang bis Ende.

## Komponenten

| Datei | Inhalt |
|---|---|
| `engine.py` | **Vektorisierte Engine**: N Spiele parallel in NumPy-Arrays. Regeln identisch zum Original (Lockstep-verifiziert). ~100 Spiele/s statt ~5/s. |
| `policy.py` | Kompaktes Encoding (115 Features statt 644 One-Hot) + MLP 115→64→32→26 (~10k Parameter statt ~85k). Immer deterministisch. |
| `train_es.py` | OpenAI-ES: antithetisches Sampling, Rank-Shaping, Adam. Kandidaten spielen gegen die aktuelle Center-Policy (Self-Play-Anker). |
| `verify_engine.py` | Lockstep-Äquivalenztest gegen die Original-Engine (300 Spiele, zugweiser Zustandsvergleich) + Batch-Smoke. |
| `evaluate.py` | Greedy-Evaluation eines Checkpoints (Completion, Score, Karten). |

## Fitness (eine einzige, keine Phasen)

```
fit = mittlerer Gegner-Score − eigener Score      # relatives Skyjo-Ziel
      − 80 · forced                                # Timeout-Malus
      + 3 · selbst_aufgedeckte_Karten              # Kaltstart-Rampe
```

Der Karten-Bonus ist selbst-abschaltend: Für Completer ist er konstant
(3×12) und kürzt sich im Rank-Shaping weg — er differenziert nur
Nicht-Completer und bildet die Rampe aus dem Kaltstart (deterministische
Zufalls-Policies beenden nie von selbst).

## Nutzung

```
python verify_engine.py        # Engine-Äquivalenz prüfen
python train_es.py 200         # 200 Generationen (Resume automatisch)
```

Checkpoints in `checkpoints/`: `center_latest.npz` (Resume),
`center_best.npz` (bestes Self-Play-Eval), `tracking.npz` (Metriken je Gen).

## Iteration 1 (220 Gens) — Ergebnis & Grenze

- Greedy Self-Play-Completion: 0 % → Peak **84 %**, Eigenkarten bis 11.7/12
- Saubere, von Gen 0 an monotone Lernkurve — **kein ε-Masking, kein Kollaps**
- ~4–7 s pro Generation (576 Spiele + Eval)

**Aufgedeckte Schwäche:** Trainiert nur gegen Kopien seiner selbst (Center),
overfittet das Modell auf Self-Play. Gegen *Zufallsgegner*: Completion nur
12 %, Score nicht besser als der Gegner. Es hat *Beenden im Self-Play*
gelernt, nicht robustes *gutes Spiel*.

## Iteration 2 — Gegner-Pool + Eigenboard-Druck

Zwei Änderungen im Trainer gegen die Iter-1-Schwäche:

1. **Gegner-Pool** statt nur Center: Kandidaten spielen gegen eine Mischung
   aus aktuellem Center, früheren Snapshots (`POOL_HISTORY`) und frischen
   Zufallsnetzen (`POOL_RANDOM`). Erzwingt robustes Spiel statt Self-Play-
   Kollusion. Snapshots werden alle `SNAPSHOT_EVERY` Gens aufgenommen.
2. **`FULL_BOARD_BONUS`**: Bonus wenn der Kandidat sein *eigenes* Board
   schließt (`own_cards == 12`) — unter seiner Kontrolle, anders als das
   Spielende (das von Gegnern abhängt). Treibt die letzten ~2 Karten auch
   gegen unkooperative Gegner. Für Voll-Completer konstant → kürzt sich im
   Rank-Shaping weg.

Das **beste Modell** wird jetzt nach **vs-Zufall-Margin** (Gegner-Score −
eigener Score) gewählt — dem echten Ziel: Gegner schlagen *und*
generalisieren. Die Evaluation misst Self-Play und vs-Zufall getrennt.
