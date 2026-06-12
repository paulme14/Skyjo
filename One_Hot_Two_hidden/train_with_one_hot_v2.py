import numpy as np
from skyjo_engine_for_one_hot import SkyjoGame
from skyjo_brain_two_hidden import SkyjoBrain_TwoHidden
import os





# HYPERPARAMETER
# Evolutionäre Parameter
POPULATION_SIZE = 50
GENERATIONS = 100
GAMES_PER_MODEL_PER_GEN_AGAINST_PARENTS = 15  # reduziert von 25: ausgewogeneres Verhältnis zu Population-Games
GAMES_PER_MODEL_PER_GEN = 10
MAX_TURNS_PER_PLAYER = 30  # max. Spielzüge pro Spieler in einem Spiel; Gesamtlimit = MAX_TURNS_PER_PLAYER * num_players
INPUT_SIZE = 644 # 36 Karten * 17 One-Hot-Encoded Werte + 15 Ablagestapel + 15 gehaltene Karte + 1 Letzte Runde Flag + 1 Phase Flag
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 64

# Selektions- und Mutationsparameter
# ITER 2: konservatives Training gegen Mutation Drift
ELITISM_RATE = 0.5  # Iter2: 0.4->0.5, 25 statt 20 Eliten, weniger Drift in der Population
#CROSSOVER_RATE = 0.5  # Prozentsatz der Kinder, die durch Crossover erzeugt werden (der Rest wird durch Mutation erzeugt)
TOP_K_SURVIVORS = 0.3  # 15 statt 10 Eltern, mehr genetische Diversität
MUTATION_RATE = 0.015  # Iter2: 0.03->0.015, halbierte Mutationsrate
MUTATION_NOISE = 0.005  # Iter2: 0.01->0.005, halbiertes Rauschen, akkumulierter Drift 1/4 so gross

# Fitness-Parameter (Training-Phase 2 / Score-Optimierung)
ILLEGAL_CHOICE_PENALTY = 10  # Strafpunkte für illegale Entscheidungen
FINISHER_BONUS = 100  # Bonus für den Spieler, der das Spiel gewinnt
COMPLETION_BONUS = 100  # Bonus wenn das Spiel regulär (nicht forced) beendet wurde — gegen Catastrophic Forgetting
CARDS_OPENED_BONUS = 5  # reduziert von 20: Score-Differenz und FINISHER_BONUS sollen dominieren
TIMEOUT_PENALTY = 300  # Legacy (Iter1: durch FORCED_COMPLETION_PENALTY ersetzt, nicht mehr im None-Pfad genutzt)
FORCED_COMPLETION_PENALTY = 50  # Iter1: Strafe bei Forced Completion (Timeout) — Stallen disincentivieren
# EPSILON DECAY PARAMETER
EPSILON_START = 1.0   # muss 1.0 bleiben: untrainierte Brains brauchen 100% Exploration damit Spiele enden
EPSILON_DECAY = 0.996  # Iter2: 0.995->0.996, langsamer, mehr Zeit in stabiler ε-Zone
EPSILON_MIN = 0.1

# ITER 1: Periodische Phase-1-Refresh in Training-Phase 2 (gegen Catastrophic Forgetting)
PHASE1_REFRESH_INTERVAL = 20  # Iter2: 30->20, alle N Gens Refresh
PHASE1_REFRESH_DURATION = 4    # Iter2: 3->4, für M Gens Phase-1-Fitness

# TRAINING-PHASE 1 FITNESS PARAMETER (nur Spiel beenden lernen, Score unwichtig)
TP1_COMPLETION_BONUS = 300              # Hauptsignal: Spiel abschließen
TP1_CARDS_OPENED_BONUS = 20             # Karten aufdecken (gewichtet, nur bei Completion)
TP1_CARDS_OPENED_BONUS_TIMEOUT = 5      # bei Timeout: starke Abwertung, damit "halb aufdecken + stallen" nicht profitabel ist
TP1_TURN_PENALTY = 5                    # pro vollständigem Spielerzug bei Completion → belohnt frühes Beenden
TP1_TIMEOUT_PENALTY = 50                # Mild: damit Evolution Richtung geben kann
TP1_ILLEGAL_PENALTY = 10                # gleich wie Training-Phase 2
TP1_EPSILON_DECAY = 0.98                # angehoben von 0.95: Epsilon bleibt länger hoch, damit das Netz genug Exploration hat bevor es greedy spielen muss

# TRAINING-TRANSITION (Training-Phase 1 → Training-Phase 2 Annealing)
TRAINING_TRANSITION_GENERATIONS = 20            # Anzahl Generationen für linearen Übergang λ: 1 → 0
TRAINING_TRANSITION_EPSILON_START = 0.4         # konsistent mit Training-Phase-2-Start
TRAINING_TRANSITION_EPSILON_DECAY = 0.98        # konsistent mit Training-Phase 2


# PERSISTIERUNG: Best-Brain mit Fitness-Sidecar + Population-Save/Load
def _fitness_sidecar(brain_path):
    """Pfad zur Fitness-Sidecar-Datei neben dem Brain-File."""
    base, _ = os.path.splitext(brain_path)
    return base + ".fitness.npz"


def save_best(brain, fitness, brain_path):
    """Speichert Brain + zugehörige Fitness, sodass beim nächsten Laden bekannt ist,
    welche Fitness das gespeicherte Brain hatte."""
    os.makedirs(os.path.dirname(brain_path) or ".", exist_ok=True)
    brain.save(brain_path)
    np.savez(_fitness_sidecar(brain_path), fitness=float(fitness))


def load_best(brain_path):
    """Lädt Brain + Fitness. Gibt (None, -inf) zurück wenn keine Sidecar-Datei existiert
    (alte Brain-Files ohne Sidecar werden ignoriert, damit das alte -inf-Verhalten nicht
    durch eine unbekannte Best-Fitness ersetzt wird)."""
    sidecar = _fitness_sidecar(brain_path)
    if not (os.path.exists(brain_path) and os.path.exists(sidecar)):
        return None, -float('inf')
    brain = SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1,
                                 hidden_size_2=HIDDEN_SIZE_2, output_size=26)
    brain.load(brain_path)
    fitness = float(np.load(sidecar)['fitness'])
    return brain, fitness


def save_population(population, directory):
    """Speichert jeden Brain einzeln als brain_NN.npz. Vorherige brain_*.npz im
    Verzeichnis werden entfernt, damit keine Reststände einer alten Population bleiben."""
    os.makedirs(directory, exist_ok=True)
    for fn in os.listdir(directory):
        if fn.startswith("brain_") and fn.endswith(".npz"):
            os.remove(os.path.join(directory, fn))
    for i, brain in enumerate(population):
        brain.save(os.path.join(directory, f"brain_{i:02d}.npz"))


def load_population(directory):
    """Lädt alle brain_NN.npz aus einem Verzeichnis (Reihenfolge nach Dateinamen).
    Gibt None zurück wenn Verzeichnis leer/nicht vorhanden ist."""
    if not os.path.isdir(directory):
        return None
    files = sorted(fn for fn in os.listdir(directory)
                   if fn.startswith("brain_") and fn.endswith(".npz"))
    if not files:
        return None
    pop = []
    for fn in files:
        brain = SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1,
                                     hidden_size_2=HIDDEN_SIZE_2, output_size=26)
        brain.load(os.path.join(directory, fn))
        pop.append(brain)
    return pop


def card_to_one_hot(card, mask):
    """ Wandelt eine Karte in ein One-Hot-Encoded Array um mit 17 Elementen:
        -2, -1, 0, 1, ..., 12, nicht sichtbar oder entfernt."""
    one_hot = np.zeros(17)  # 14 mögliche Werte: -2 bis 12, nicht sichtbar oder entfernt
    if mask == 0:  # verdeckt
        one_hot[15] = 1
    elif mask == 2:  # entfernt
        one_hot[16] = 1
    else:  # sichtbare Karte
        index = card + 2  # Karte -2 wird zu Index 0, Karte 12 wird zu Index 14
        one_hot[int(index)] = 1

    return one_hot

def translate_state(state):
    """ Übersetzt den Zustand in ein One-Hot-Encoded Array."""
    # 0-611: 17 One-Hot-Encoded Werte für jede der 36 Karten (12 pro Spieler) basierend auf Wert und Sichtbarkeit
    # 612-626: One-Hot-Encoded Werte für Ablagestapel (15 Werte) und gehaltene Karte (15 Werte)
    # 627: Letzte Runde Flag
    # 628: Aktuelle Phase (1 oder 2, normalisiert auf 0 oder 1)
    # Annahme: state ist ein Array mit Kartenwerten und Masken
    one_hot_state = np.array([])
    for player in range(3):  # eigener Spieler + 2 Gegner
        for card in range(12):
            card_value = state[player * 24 + card]  # Kartenwert
            card_mask = state[player * 24 + 12 + card]  # Sichtbarkeitsmaske
            one_hot_card = card_to_one_hot(card_value, card_mask)
            one_hot_state = np.concatenate((one_hot_state, one_hot_card))
    # Ablagestapel
    top_card_discard = np.zeros(15) 
    if state[72] is not None and state[75] == 1:  # Ablagestapel ist immer sichtbar, aber nur relevant in Phase 1
        top_card_discard[int(state[72] + 2)] = 1  # Karte -2 wird zu Index 0, Karte 12 wird zu Index 14
        one_hot_state = np.concatenate((one_hot_state, top_card_discard))  # Ablagestapel ist immer sichtbar
    else:
        one_hot_state = np.concatenate((one_hot_state, top_card_discard))  # Kein Ablagestapel oder irrelevant
    # Gehaltene Karte (nur relevant in Phase 2)
    if state[73] is not None and state[75] == 2:  # Gehaltene Karte ist nur relevant in Phase 2
        held_card_one_hot = np.zeros(15)
        held_card_one_hot[int(state[73]) + 2] = 1  # Karte -2 wird zu Index 0, Karte 12 wird zu Index 14
        one_hot_state = np.concatenate((one_hot_state, held_card_one_hot))
    else:
        one_hot_state = np.concatenate((one_hot_state, np.zeros(15)))  # Keine gehaltene Karte oder irrelevant
    # Letzte Runde Flag
    one_hot_state = np.concatenate((one_hot_state, np.array([state[74]])))
    # Aktuelle Phase
    one_hot_state = np.concatenate((one_hot_state, np.array([state[75] - 1])))  # Phase 1 oder 2, normalisiert auf 0 oder 1

    return one_hot_state


def choose_action(logits, mask, phase, epsilon=0.1):
    """ Wählt eine Aktion basierend auf den Logits, der Maske, der Phase und einem Epsilon-Wert für Exploration."""
    chosen_ation_was_legal = True
    
    if phase == 1:
        if np.random.rand() < epsilon:
            action = np.random.randint(0, 2)  # Zufällig: Ablage oder Deck
        else:
            action = np.argmax(logits[:2])
            if np.argmax(logits) != action:
                chosen_ation_was_legal = False
        return action, chosen_ation_was_legal
    elif phase == 2:

        # Zufallige Aktion
        if np.random.rand() < epsilon:
            legal_actions = np.where(mask == 1)[0] 
            action = np.random.choice(legal_actions) - 2 
        else:
            masked_logits = np.copy(logits)
            masked_logits[mask == 0] = -1e10  # Setze Logits illegaler Aktionen auf einen sehr niedrigen Wert
            action = np.argmax(masked_logits)  # Karte tauschen oder ablegen und verdeckte Karte aufdecken -> 24 Aktionen
            
            if np.argmax(logits) != action:
                chosen_ation_was_legal = False
        return action - 2, chosen_ation_was_legal  # Aktionen 2-25 (Phase 2) werden auf 0-23 abgebildet
    else:
        raise ValueError("Ungültige Phase in choose_action: " + str(phase))



def play_game(players: list[SkyjoBrain_TwoHidden], env: SkyjoGame, epsilon=0.1):
    env.reset()
    done = False
    turns = 0
    max_turns = MAX_TURNS_PER_PLAYER * env.num_players
    track_illegal_choice = np.zeros(len(players))  # Array, um illegale Entscheidungen zu verfolgen
    # Zufälligen Spieler auswählen, der beginnt
    start_player = np.random.randint(0, len(players))
    env.current_player = start_player
    # Ein Schleifendurchlauf = ein vollständiger Spielerzug (Phase 1 ziehen + Phase 2 ausspielen).
    # Phase 1 kann das Spiel nicht beenden (kein round_end-Check), nur Phase 2.
    while not done and turns < max_turns:
        current_player = env.current_player
        brain = players[current_player]

        # Phase 1: Karte ziehen (Ablage oder Deck)
        state = translate_state(env.get_state())
        logits = brain.predict(state)
        mask = env.get_legal_mask()
        action, chose_legal = choose_action(logits, mask, env.phase, epsilon)
        if not chose_legal:
            track_illegal_choice[current_player] += 1
        _, done = env.step(action)

        # Phase 2: gezogene Karte einsetzen oder verdeckte Karte aufdecken
        state = translate_state(env.get_state())
        logits = brain.predict(state)
        mask = env.get_legal_mask()
        action, chose_legal = choose_action(logits, mask, env.phase, epsilon)
        if not chose_legal:
            track_illegal_choice[current_player] += 1
        _, done = env.step(action)

        turns += 1

    # Zähle geöffnete Karten für jeden Spieler
    cards_opened = [np.sum(env.visible[p] >= 1) for p in range(len(players))]
    # ITER 1: Forced Completion — bei Timeout werden alle verdeckten Karten zwangsaufgedeckt,
    # damit das Spiel immer einen Score liefert (kein DNF-Rauschen, sauberes Credit-Assignment).
    forced = not done
    if forced:
        env.visible[env.visible == 0] = 1
    finisher_id = env.finisher_id if done else None
    return env.get_score(), track_illegal_choice, finisher_id, cards_opened, turns, forced

def evaluate_fitness(population: list[SkyjoBrain_TwoHidden], scores, illegal_choices, finisher_id, cards_opened, turns, forced=False):
    # ITER 1: Forced Completion — jedes Spiel liefert einen Score. Bei forced=True gibt es
    # keinen COMPLETION/FINISHER-Bonus, stattdessen FORCED_COMPLETION_PENALTY für alle Spieler.
    fitness_scores = np.zeros(len(population))
    for i in range(len(population)):
        own_score = scores[i]
        opponents_scores = [scores[j] for j in range(len(population)) if j != i]
        # Fitness, je höher, desto besser.
        # Wir wollen einen niedrigen eigenen Score und hohe Scores der Gegner.
        fitness = 100 - own_score + np.mean(opponents_scores)
        # Auswahl illegaler Entscheidungen in die Fitness einbeziehen
        fitness -= illegal_choices[i] * ILLEGAL_CHOICE_PENALTY  # Strafpunkte für illegale Entscheidungen
        fitness += float(cards_opened[i]) * CARDS_OPENED_BONUS  # Bonus für geöffnete Karten

        if forced:
            fitness -= FORCED_COMPLETION_PENALTY  # Stallen bis zum Timeout wird bestraft
        else:
            fitness += COMPLETION_BONUS  # reguläres Spielende belohnen (gegen Catastrophic Forgetting)
            # Siegerbonus hinzufügen, um das Gewinnen zu belohnen
            if finisher_id == i:
                fitness += FINISHER_BONUS  # Bonus für den Sieger
        fitness_scores[i] = fitness
    return fitness_scores


def evaluate_fitness_training_phase1(population: list[SkyjoBrain_TwoHidden], scores, illegal_choices, finisher_id, cards_opened, turns, forced=False):
    """Training-Phase-1-Fitness: Hauptsignal ist 'Spiel beenden'.

    - Bei Completion: voller Cards-Opened-Bonus + Completion-Bonus, davon abgezogen wird
      eine Turn-Penalty (frühes Beenden wird belohnt).
    - Bei Forced Completion (Timeout): Cards-Opened wird stark abgewertet (TP1_CARDS_OPENED_BONUS_TIMEOUT),
      damit "halb aufdecken und stallen" nicht profitabel ist.
    """
    fitness_scores = np.zeros(len(population))
    if forced:  # Timeout / Forced Completion
        fitness_scores -= TP1_TIMEOUT_PENALTY
        fitness_scores -= illegal_choices * TP1_ILLEGAL_PENALTY
        fitness_scores += np.array(cards_opened, dtype=float) * TP1_CARDS_OPENED_BONUS_TIMEOUT
    else:  # Regulär abgeschlossen
        for i in range(len(population)):
            fitness_scores[i] = (TP1_COMPLETION_BONUS
                                 - turns * TP1_TURN_PENALTY
                                 + float(cards_opened[i]) * TP1_CARDS_OPENED_BONUS
                                 - illegal_choices[i] * TP1_ILLEGAL_PENALTY)
    return fitness_scores


def evaluate_fitness_blend(lam, population, scores, illegal_choices, finisher_id, cards_opened, turns, forced=False):
    """Lineares Blending zwischen Training-Phase-1- und Training-Phase-2-Fitness.
    λ=1.0 → reine Training-Phase-1-Fitness, λ=0.0 → reine Training-Phase-2-Fitness."""
    f1 = evaluate_fitness_training_phase1(population, scores, illegal_choices, finisher_id, cards_opened, turns, forced=forced)
    f2 = evaluate_fitness(population, scores, illegal_choices, finisher_id, cards_opened, turns, forced=forced)
    return lam * f1 + (1.0 - lam) * f2


def evaluate_population(population: list[SkyjoBrain_TwoHidden], parents: list[SkyjoBrain_TwoHidden], random_benchmark: list[SkyjoBrain_TwoHidden], epsilon=0.1, fitness_fn=None):
    if fitness_fn is None:
        fitness_fn = evaluate_fitness

    total_fitness = np.zeros(POPULATION_SIZE)
    games_played = np.zeros(POPULATION_SIZE)
    env = SkyjoGame()
    games_forced = 0


    if parents is not None:
        for _ in range(GAMES_PER_MODEL_PER_GEN_AGAINST_PARENTS):
            for i in range(POPULATION_SIZE):
                # Jeder Brain spielt gegen 2 zufällige Gegner aus den Eltern
                opponents = np.random.choice(len(parents), size=2, replace=False)
                players = [population[i]] + [parents[j] for j in opponents]
                # Spiel spielen
                raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced = play_game(players, env, epsilon)
                if forced:
                    games_forced += 1
                # Fitness bewerten
                fitness_scores = fitness_fn(players, raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced=forced)
                total_fitness[i] += fitness_scores[0]  # Fitness des eigenen Brain hinzufügen
                games_played[i] += 1

    for _ in range(GAMES_PER_MODEL_PER_GEN):
        for i in range(POPULATION_SIZE):
            # Jeder Brain spielt gegen 2 zufällige Gegner aus der Population
            opponents = np.random.choice([j for j in range(POPULATION_SIZE) if j != i], size=2, replace=False)
            players = [population[i]] + [population[j] for j in opponents]
            # Spiel spielen
            raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced = play_game(players, env, epsilon)
            if forced:
                games_forced += 1
            # Fitness bewerten
            fitness_scores = fitness_fn(players, raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced=forced)
            total_fitness[i] += fitness_scores[0]  # Fitness des eigenen Brain hinzufügen
            games_played[i] += 1
            for opponent_index, opponent in enumerate(opponents):
                total_fitness[opponent] += fitness_scores[opponent_index + 1]  # Fitness der Gegner hinzufügen
                games_played[opponent] += 1

    average_fitness = total_fitness / games_played
    return average_fitness, games_forced


def uniform_crossover(parent1: SkyjoBrain_TwoHidden, parent2: SkyjoBrain_TwoHidden):
    # Implement later
    pass

def create_children(population: list[SkyjoBrain_TwoHidden], fitness_scores):
    # Elitism
    num_elites = int(ELITISM_RATE * POPULATION_SIZE)
    new_population = population[:num_elites]  # Behalte die besten Modelle direkt bei
    # Mutation 
    select_range = int(TOP_K_SURVIVORS * POPULATION_SIZE)
    for _ in range(num_elites, POPULATION_SIZE):
        parent = np.random.choice(population[:select_range])  # Wähle einen Elternteil aus den Top-K-Modellen
        child = parent.copy()  # Erstelle eine Kopie des Elternteils
        child.mutate(rate=MUTATION_RATE, noise=MUTATION_NOISE)  # Mutieren des Kindes
        new_population.append(child)
    return new_population



def run_evolution(initial_population=None, gen_start=0, generations=None, fitness_fn=None,
                  fitness_fn_for_gen=None,
                  epsilon_start=None, epsilon_decay=None,
                  best_brain_path=None, tracking_path=None):
    """Evolutionärer Hauptloop.

    Entweder `fitness_fn` (konstant über alle Generationen) ODER `fitness_fn_for_gen`
    (Callable: gen → fitness_fn) übergeben. Wenn beides gesetzt ist, hat `fitness_fn_for_gen`
    Priorität — das wird vom Annealing-Übergang genutzt, um λ je Generation zu variieren.
    """
    if fitness_fn is None:
        fitness_fn = evaluate_fitness
    if fitness_fn_for_gen is None:
        fitness_fn_for_gen = lambda gen: fitness_fn
    if epsilon_start is None:
        epsilon_start = EPSILON_START
    if epsilon_decay is None:
        epsilon_decay = EPSILON_DECAY
    if generations is None:
        generations = GENERATIONS
    if best_brain_path is None:
        best_brain_path = os.path.join("Brains", "best_global_brain.npz")
    if tracking_path is None:
        tracking_path = os.path.join("Tracking", "training_tracking.npz")
    os.makedirs(os.path.dirname(tracking_path) or ".", exist_ok=True)

    parents = None
    random_benchmark = [SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1, hidden_size_2=HIDDEN_SIZE_2, output_size=26) for _ in range(POPULATION_SIZE)]

    if initial_population is not  None:
        population = initial_population
    else:
        population = [SkyjoBrain_TwoHidden(input_size=INPUT_SIZE, hidden_size_1=HIDDEN_SIZE_1, hidden_size_2=HIDDEN_SIZE_2, output_size=26) for _ in range(POPULATION_SIZE)]

    # Best-Brain + zugehörige Fitness aus einem früheren Lauf laden, sodass ein
    # Resume nicht jedes neue Brain unbeschwert als "besser" einstuft.
    best_global_brain, best_global_fitness = load_best(best_brain_path)
    best_brain_current_gen = None

    tracking_dict = {
        "games_forced_per_gen": [],
        "best_fitness_per_gen": [],
        "average_fitness_per_gen": [],
        "average_fitness_against_benchmark_per_gen": []}

    # Epsilon-Greedy

    for gen in range(gen_start, gen_start + generations):
        # current epsilon
        epsilon = max(EPSILON_MIN, epsilon_start * (epsilon_decay ** gen))

        current_fitness_fn = fitness_fn_for_gen(gen)
        fitness_scores, games_forced = evaluate_population(population, parents, random_benchmark, epsilon, fitness_fn=current_fitness_fn)
        print(f"Gen {gen}: {games_forced} games forced, best fit: {np.max(fitness_scores)}, avg fit: {np.mean(fitness_scores)}")
        tracking_dict["games_forced_per_gen"].append(games_forced)
        tracking_dict["best_fitness_per_gen"].append(np.max(fitness_scores))
        tracking_dict["average_fitness_per_gen"].append(np.mean(fitness_scores))
        # Ranking der Population basierend auf der Fitness 
        ranked_indices = np.argsort(fitness_scores)[::-1]
        # Sortieren der Population entsprechend der Fitness
        population = [population[i] for i in ranked_indices]
        # Sortieren der Fitness Scores entsprechend der Rangfolge
        fitness_scores = fitness_scores[ranked_indices]

        # Die Brains die zur Forpflanzung genutzt werden (TOP_K_SURVIVORS) spielen je 5 Spiele gegen 2 zufällige Benchmark Gegner
        num_survivors = int(TOP_K_SURVIVORS * POPULATION_SIZE)
        benchmark_fitness_scores = np.zeros(num_survivors)
        benchmark_games_completed = np.zeros(num_survivors)
        for _ in range(5):
            for i in range(num_survivors):
                opponents = np.random.choice(len(random_benchmark), size=2, replace=False)
                players = [population[i]] + [random_benchmark[j] for j in opponents]
                raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced = play_game(players, SkyjoGame(), epsilon)
                if not forced:  # nur natürlich beendete Spiele als "completion" werten
                    bench_fit = evaluate_fitness(players, raw_scores, illegal_choices, finisher_id, cards_opened, turns, forced=False)
                    benchmark_fitness_scores[i] += bench_fit[0]
                    benchmark_games_completed[i] += 1
        avg_benchmark = np.where(
            benchmark_games_completed > 0,
            benchmark_fitness_scores / benchmark_games_completed,
            0.0
        )
        total_completed = int(np.sum(benchmark_games_completed))
        print(f"Benchmark games: Gen {gen}: best fit: {np.max(avg_benchmark):.1f}, avg fit: {np.mean(avg_benchmark):.1f}, completion: {total_completed}/{5 * num_survivors} games")
        tracking_dict["average_fitness_against_benchmark_per_gen"].append(np.mean(avg_benchmark))


        # neue Population erstellen
        num_parents = int(TOP_K_SURVIVORS * POPULATION_SIZE)
        parents = [model.copy() for model in population[:num_parents]]  # Kopieren der Top-K-Modelle als Eltern für die nächste Generation
        population = create_children(population, fitness_scores)
        # Speichern des besten Brains der aktuellen Generation
        best_brain_current_gen = population[0]
    
        # Aktualisieren des besten globalen Brains, wenn der beste Brain der aktuellen Generation besser ist als der bisherige beste globale Brain
        if best_global_brain is None or fitness_scores[0] > best_global_fitness:
            best_global_brain = best_brain_current_gen.copy()
            best_global_fitness = fitness_scores[0]
            save_best(best_global_brain, best_global_fitness, best_brain_path)
            print(f"New best global brain found in generation {gen} with fitness {best_global_fitness}")

        # Speichern des tracking dicts
        np.savez(tracking_path, **tracking_dict)

    # Final-Save (falls überhaupt ein Best-Brain existiert)
    if best_global_brain is not None:
        save_best(best_global_brain, best_global_fitness, best_brain_path)
    return population  # sortiert nach Fitness (best first)


TRAINING_PHASE1_BEST_BRAIN_PATH      = os.path.join("Brains", "training_phase1_best_brain.npz")
TRAINING_PHASE1_POPULATION_DIR       = os.path.join("Brains", "training_phase1_population")
TRAINING_PHASE1_TRACKING_PATH        = os.path.join("Tracking", "training_phase1_tracking.npz")
TRAINING_TRANSITION_BEST_BRAIN_PATH  = os.path.join("Brains", "training_transition_best_brain.npz")
TRAINING_TRANSITION_POPULATION_DIR   = os.path.join("Brains", "training_transition_population")
TRAINING_TRANSITION_TRACKING_PATH    = os.path.join("Tracking", "training_transition_tracking.npz")
TRAINING_PHASE2_BEST_BRAIN_PATH      = os.path.join("Brains", "best_global_brain.npz")
TRAINING_PHASE2_TRACKING_PATH        = os.path.join("Tracking", "training_phase2_tracking.npz")


def run_training_phase1(generations=60, initial_population=None, gen_start=0):
    """Training-Phase 1: Nur das Spiel beenden lernen. Score unwichtig.

    Mit initial_population + gen_start kann ein vorheriger Lauf fortgesetzt werden:
      pop = load_population(TRAINING_PHASE1_POPULATION_DIR)
      run_training_phase1(generations=30, initial_population=pop, gen_start=30)
    """
    print("=" * 60)
    print("TRAINING-PHASE 1: Spielbeenden lernen")
    if gen_start > 0:
        print(f"  (Resume ab Generation {gen_start})")
    print("=" * 60)
    if initial_population is None:
        initial_population = load_population(TRAINING_PHASE1_POPULATION_DIR)
        if initial_population is not None:
            print(f"Gespeicherte Training-Phase-1-Population geladen ({len(initial_population)} Brains).")
    pop = run_evolution(
        initial_population=initial_population,
        gen_start=gen_start,
        generations=generations,
        fitness_fn=evaluate_fitness_training_phase1,
        epsilon_start=1.0,
        epsilon_decay=TP1_EPSILON_DECAY,
        best_brain_path=TRAINING_PHASE1_BEST_BRAIN_PATH,
        tracking_path=TRAINING_PHASE1_TRACKING_PATH,
    )
    save_population(pop, TRAINING_PHASE1_POPULATION_DIR)
    print(f"Training-Phase 1 abgeschlossen. Population gespeichert in {TRAINING_PHASE1_POPULATION_DIR}/")
    return pop


def run_training_transition(initial_population=None, generations=TRAINING_TRANSITION_GENERATIONS):
    """Trainings-Übergangsphase: lineares Annealing der Fitness von Training-Phase 1 zu Training-Phase 2.

    λ läuft linear von 1.0 (gen=0, reine Training-Phase-1-Fitness) auf 0.0
    (gen=generations-1, reine Training-Phase-2-Fitness). So bleibt das
    'Spiel beenden'-Signal aufrecht, während der Score-Druck langsam anzieht.
    """
    print("=" * 60)
    print(f"TRAINING-ÜBERGANG: lineares Annealing Training-Phase 1 → Training-Phase 2 ({generations} Generationen)")
    print("=" * 60)
    if initial_population is None:
        initial_population = load_population(TRAINING_PHASE1_POPULATION_DIR)
        if initial_population is None:
            print(f"WARN: keine Training-Phase-1-Population in {TRAINING_PHASE1_POPULATION_DIR} gefunden — Übergang startet mit zufälligen Brains.")
        else:
            print(f"Training-Phase-1-Population aus {TRAINING_PHASE1_POPULATION_DIR} geladen ({len(initial_population)} Brains).")

    denom = max(generations - 1, 1)
    def fitness_fn_for_gen(gen):
        lam = max(0.0, 1.0 - gen / denom)
        return lambda pop, scores, illegal, finisher, opened, turns, forced=False: evaluate_fitness_blend(
            lam, pop, scores, illegal, finisher, opened, turns, forced=forced)

    pop = run_evolution(
        initial_population=initial_population,
        generations=generations,
        fitness_fn_for_gen=fitness_fn_for_gen,
        epsilon_start=TRAINING_TRANSITION_EPSILON_START,
        epsilon_decay=TRAINING_TRANSITION_EPSILON_DECAY,
        best_brain_path=TRAINING_TRANSITION_BEST_BRAIN_PATH,
        tracking_path=TRAINING_TRANSITION_TRACKING_PATH,
    )
    save_population(pop, TRAINING_TRANSITION_POPULATION_DIR)
    print(f"Trainings-Übergangsphase abgeschlossen. Population gespeichert in {TRAINING_TRANSITION_POPULATION_DIR}/")
    return pop


def run_training_phase2(initial_population=None, generations=100):
    """Training-Phase 2: Score optimieren, startet idealerweise mit der Population aus der
    Trainings-Übergangsphase. Wenn initial_population=None ist, wird zuerst die Training-
    Transition-Population versucht, dann die Training-Phase-1-Population — so ist
    Training-Phase 2 unabhängig von vorherigen Schritten startbar.
    """
    print("=" * 60)
    print("TRAINING-PHASE 2: Score-Optimierung")
    print(f"  Phase-1-Refresh: alle {PHASE1_REFRESH_INTERVAL} Gens fuer {PHASE1_REFRESH_DURATION} Gens")
    print("=" * 60)
    if initial_population is None:
        initial_population = load_population(TRAINING_TRANSITION_POPULATION_DIR)
        if initial_population is not None:
            print(f"Training-Transition-Population aus {TRAINING_TRANSITION_POPULATION_DIR} geladen ({len(initial_population)} Brains).")
        else:
            initial_population = load_population(TRAINING_PHASE1_POPULATION_DIR)
            if initial_population is not None:
                print(f"Training-Phase-1-Population aus {TRAINING_PHASE1_POPULATION_DIR} geladen ({len(initial_population)} Brains).")
            else:
                print("WARN: weder Training-Transition- noch Training-Phase-1-Population gefunden — Training-Phase 2 startet mit zufälligen Brains.")

    # ITER 1: Periodische Phase-1-Refresh — alle PHASE1_REFRESH_INTERVAL Gens werden für
    # PHASE1_REFRESH_DURATION Gens die Phase-1-Kriterien (Completion-Fokus) angewandt,
    # um Catastrophic Forgetting der Spielbeenden-Fähigkeit zu verhindern.
    def fitness_fn_for_gen(gen):
        cycle_pos = gen % PHASE1_REFRESH_INTERVAL
        if cycle_pos < PHASE1_REFRESH_DURATION:
            return evaluate_fitness_training_phase1
        return evaluate_fitness

    run_evolution(
        initial_population=initial_population,
        generations=generations,
        fitness_fn_for_gen=fitness_fn_for_gen,
        epsilon_start=0.4,      # niedriger: trainierte Brains brauchen weniger Exploration
        epsilon_decay=EPSILON_DECAY,
        best_brain_path=TRAINING_PHASE2_BEST_BRAIN_PATH,
        tracking_path=TRAINING_PHASE2_TRACKING_PATH,
    )


if __name__ == "__main__":
    # ITER 2 Hauptlauf: Transition-Population (vom letzten Lauf) laden, 300 Gens Phase 2
    transition_pop = load_population(TRAINING_TRANSITION_POPULATION_DIR)
    print(f"Transition-Population geladen: {len(transition_pop)} Brains")
    run_training_phase2(initial_population=transition_pop, generations=300)
