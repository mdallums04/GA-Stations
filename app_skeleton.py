"""
Genetic Algorithm — Emergency Fire Station Placement
AIT-204 | Streamlit App Skeleton

Your task: implement the three functions marked with TODO.
The rest of the app is already wired up — once your GA works,
the city map and evolution chart will come to life.

Run with:  streamlit run app_skeleton.py
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
from typing import List, Tuple

# ---------------------------------------------------------------------------
# CONSTANTS  (do not change these)
# ---------------------------------------------------------------------------

GRID_SIZE = 20       # The city is a 20x20 grid
NUM_STATIONS = 5     # We place exactly 5 fire stations

# ---------------------------------------------------------------------------
# CITY MAP  (pre-built — do not change)
# ---------------------------------------------------------------------------

def _build_city(seed: int = 42) -> np.ndarray:
    """
    Generate a reproducible city population-density map.
    Values range from ~0 (empty) to 1.0 (densely populated).
    Five population clusters are scattered around the grid.
    """
    rng = np.random.default_rng(seed)
    city = np.zeros((GRID_SIZE, GRID_SIZE))
    cluster_centers = [(4, 4), (4, 15), (10, 10), (15, 3), (15, 16)]
    spreads = [6, 5, 8, 5, 6]
    for (cy, cx), spread in zip(cluster_centers, spreads):
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                dist_sq = (r - cy) ** 2 + (c - cx) ** 2
                city[r, c] += np.exp(-dist_sq / (2 * spread))
    # Add a small amount of baseline population everywhere
    city += rng.uniform(0, 0.05, city.shape)
    city /= city.max()   # Normalise to [0, 1]
    return city

CITY = _build_city()

# ---------------------------------------------------------------------------
# TYPE ALIAS
# ---------------------------------------------------------------------------

# An Individual is a list of NUM_STATIONS (row, col) tuples — no duplicates.
Individual = List[Tuple[int, int]]

# ---------------------------------------------------------------------------
# GA COMPONENT 1 — already implemented for you
# ---------------------------------------------------------------------------

def create_individual() -> Individual:
    """
    Create one random individual: a list of NUM_STATIONS unique (row, col) positions.

    This defines our REPRESENTATION.  Every chromosome is a list of exactly
    5 grid coordinates, e.g. [(2, 7), (10, 3), (14, 18), (0, 11), (8, 8)].
    """
    all_cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    return random.sample(all_cells, NUM_STATIONS)


# ---------------------------------------------------------------------------
# GA COMPONENT 2 — YOUR TURN
# ---------------------------------------------------------------------------

def calculate_fitness(individual: Individual, city: np.ndarray) -> float:
    """
    Score a station placement.  HIGHER score = BETTER placement.

    A placement is good when residents can reach a fire station quickly.
    We approximate "response time" with Euclidean distance to the nearest station,
    weighted by how many people live in each cell (population density).

    Algorithm sketch
    ----------------
    total_weighted_distance = 0
    total_population = 0

    for every cell (r, c) in the grid:
        pop = city[r, c]          # population weight of this cell
        nearest_dist = minimum Euclidean distance from (r, c) to any station

        total_weighted_distance += pop * nearest_dist
        total_population        += pop

    avg_weighted_distance = total_weighted_distance / total_population

    Because the GA *maximises* fitness, return the negative of this average
    (lower average distance → less negative → higher fitness).

    Parameters
    ----------
    individual : list of (row, col) tuples
    city       : 2-D numpy array of population densities

    Returns
    -------
    float  — fitness score (higher is better; will be ≤ 0)
    """
    total_weighted_distance = 0.0
    total_population = 0.0

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            pop = city[r, c]

            # Find distance to closest station
            nearest_dist = min(
                np.sqrt((r - sr) ** 2 + (c - sc) ** 2)
                for sr, sc in individual
            )

            total_weighted_distance += pop * nearest_dist
            total_population += pop

    avg_weighted_distance = total_weighted_distance / total_population

    return -avg_weighted_distance



# ---------------------------------------------------------------------------
# GA COMPONENT 3 — already implemented for you
# ---------------------------------------------------------------------------

def selection(
    population: List[Individual],
    fitnesses: List[float],
    tournament_size: int = 3,
) -> Individual:
    """
    Tournament selection: randomly pick `tournament_size` individuals,
    return the one with the highest fitness.

    This gives better individuals a higher *chance* of being selected,
    while still allowing weaker ones to occasionally win — preserving diversity.
    """
    contenders = random.sample(list(zip(population, fitnesses)), tournament_size)
    winner = max(contenders, key=lambda pair: pair[1])
    return winner[0]


# ---------------------------------------------------------------------------
# GA COMPONENT 4 — YOUR TURN
# ---------------------------------------------------------------------------

def crossover(
    parent1: Individual, parent2: Individual
) -> Tuple[Individual, Individual]:
    """
    Combine two parents to produce two children.

    Challenge: each individual is a SET of positions — no duplicates allowed.
    A simple "cut at index k and swap" can create children with duplicate
    stations or children that have fewer than NUM_STATIONS stations.

    Suggested strategy — pool crossover
    ------------------------------------
    1. Combine the stations from both parents into one pool (as a set,
       so you automatically remove any station that appears in both).
    2. Shuffle the pool.
    3. Deal the first NUM_STATIONS stations to child1, the next NUM_STATIONS to child2.
    4. If the pool has fewer than 2 * NUM_STATIONS unique positions (because
       both parents shared some stations), fill up the remaining slots with
       randomly chosen cells that are not already in the child.

    You are free to use a different strategy — document your choice.

    Parameters
    ----------
    parent1, parent2 : individuals (lists of (row, col) tuples)

    Returns
    -------
    (child1, child2) — two new individuals, each with exactly NUM_STATIONS
                       unique positions
    """
    # Step 1: combine and remove duplicates
    pool = list(set(parent1 + parent2))
    random.shuffle(pool)

    def build_child():
        child = []

        # Take from pool first
        for pos in pool:
            if pos not in child:
                child.append(pos)
            if len(child) == NUM_STATIONS:
                break

        # Fill remaining if needed
        all_cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
        while len(child) < NUM_STATIONS:
            candidate = random.choice(all_cells)
            if candidate not in child:
                child.append(candidate)

        return child

    return build_child(), build_child()



# ---------------------------------------------------------------------------
# GA COMPONENT 5 — YOUR TURN
# ---------------------------------------------------------------------------

def mutate(individual: Individual, mutation_rate: float = 0.15) -> Individual:
    """
    Randomly modify an individual to maintain population diversity.

    For each station in the individual, with probability `mutation_rate`,
    replace it with a randomly chosen cell that is NOT already occupied
    by another station in this individual.

    Parameters
    ----------
    individual    : an individual (list of (row, col) tuples)
    mutation_rate : probability [0, 1] that each station is moved

    Returns
    -------
    A (possibly modified) individual with exactly NUM_STATIONS unique positions.
    """
    new_individual = individual.copy()
    all_cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]

    for i in range(NUM_STATIONS):
        if random.random() < mutation_rate:
            # Pick a new position not already used
            while True:
                candidate = random.choice(all_cells)
                if candidate not in new_individual:
                    new_individual[i] = candidate
                    break

    return new_individual


# ---------------------------------------------------------------------------
# EVOLUTION LOOP  (already implemented — do not modify)
# ---------------------------------------------------------------------------

def evolve_one_generation(
    population: List[Individual],
    fitnesses: List[float],
    mutation_rate: float,
) -> List[Individual]:
    """
    Produce the next generation using elitism + selection + crossover + mutation.

    Elitism: the single best individual is copied unchanged to the next generation,
    guaranteeing the best-found solution never gets lost.
    """
    next_gen: List[Individual] = []

    # Elitism — preserve the best
    best_idx = fitnesses.index(max(fitnesses))
    next_gen.append(list(population[best_idx]))

    # Fill the rest of the population
    while len(next_gen) < len(population):
        p1 = selection(population, fitnesses)
        p2 = selection(population, fitnesses)
        c1, c2 = crossover(p1, p2)
        c1 = mutate(c1, mutation_rate)
        c2 = mutate(c2, mutation_rate)
        next_gen.extend([c1, c2])

    return next_gen[: len(population)]


# ---------------------------------------------------------------------------
# VISUALISATION HELPERS  (already implemented — do not modify)
# ---------------------------------------------------------------------------

def plot_city(city: np.ndarray, stations: Individual | None = None) -> plt.Figure:
    """Draw the city heat-map and, optionally, the current station positions."""
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(city, cmap="YlOrRd", origin="upper", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, label="Population density")

    if stations:
        for r, c in stations:
            ax.plot(c, r, marker="^", color="royalblue", markersize=14,
                    markeredgecolor="white", markeredgewidth=1.5, zorder=5)

    station_patch = mpatches.Patch(color="royalblue", label="Fire station")
    ax.legend(handles=[station_patch], loc="upper right", fontsize=8)
    ax.set_title("City map — population density", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    return fig


def plot_evolution(history: List[float]) -> plt.Figure:
    """Line chart of best fitness over generations."""
    fig, ax = plt.subplots(figsize=(5, 2.5))
    ax.plot(history, color="steelblue", linewidth=2)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness")
    ax.set_title("Evolution progress")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# STREAMLIT UI  (already implemented — do not modify)
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Fire Station Optimizer", layout="wide")
    st.title("Emergency Fire Station Placement — Genetic Algorithm")
    st.markdown(
        "Evolve the optimal placement of **5 fire stations** to minimise "
        "average weighted response distance across the city."
    )

    # ---- Sidebar controls ------------------------------------------------
    with st.sidebar:
        st.header("GA Parameters")
        pop_size      = st.slider("Population size",   20,  300,  60, step=10)
        mutation_rate = st.slider("Mutation rate",    0.01, 0.50, 0.15, step=0.01)
        num_gens      = st.slider("Generations",        20,  500, 150, step=10)
        run_btn       = st.button("Evolve!", type="primary", use_container_width=True)
        st.markdown("---")
        st.markdown(
            "**How to read the map**\n\n"
            "- Dark red = high population density\n"
            "- Blue triangles = fire station locations\n"
            "- Fitness improves (becomes less negative) as stations "
            "cover dense areas more efficiently."
        )

    # ---- Layout ----------------------------------------------------------
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("City Map")
        map_placeholder = st.empty()
        map_placeholder.pyplot(plot_city(CITY))

    with right_col:
        st.subheader("Evolution Chart")
        chart_placeholder = st.empty()
        st.subheader("Current Best Fitness")
        metric_placeholder = st.empty()

    # ---- Run GA ----------------------------------------------------------
    if run_btn:
        # Validate that the student has implemented the required functions
        test_ind = create_individual()
        try:
            fit = calculate_fitness(test_ind, CITY)
            if fit is None:
                st.error(
                    "calculate_fitness() returned None. "
                    "Make sure your implementation returns a float."
                )
                return
            c1, c2 = crossover(test_ind, create_individual())
            if c1 is None or c2 is None:
                st.error(
                    "crossover() returned None. "
                    "Make sure your implementation returns two individuals."
                )
                return
            m = mutate(test_ind, mutation_rate)
            if m is None:
                st.error(
                    "mutate() returned None. "
                    "Make sure your implementation returns an individual."
                )
                return
        except Exception as exc:
            st.error(f"Error in your GA functions: {exc}")
            return

        # Initialise population
        population = [create_individual() for _ in range(pop_size)]
        best_fitness_history: List[float] = []
        progress = st.progress(0, text="Evolving…")

        for gen in range(num_gens):
            fitnesses = [calculate_fitness(ind, CITY) for ind in population]
            best_fit = max(fitnesses)
            best_ind = population[fitnesses.index(best_fit)]
            best_fitness_history.append(best_fit)

            # Update UI every 5 generations to keep it smooth
            if gen % 5 == 0 or gen == num_gens - 1:
                map_placeholder.pyplot(plot_city(CITY, best_ind))
                chart_placeholder.pyplot(plot_evolution(best_fitness_history))
                metric_placeholder.metric(
                    "Best fitness (generation {})".format(gen + 1),
                    f"{best_fit:.4f}",
                )
                progress.progress(
                    (gen + 1) / num_gens,
                    text=f"Generation {gen + 1} / {num_gens}",
                )
            plt.close("all")

            population = evolve_one_generation(population, fitnesses, mutation_rate)

        progress.empty()
        st.success(
            f"Evolution complete!  "
            f"Best fitness after {num_gens} generations: **{best_fitness_history[-1]:.4f}**"
        )
        st.caption(
            "Tip: re-run with a higher population size or more generations "
            "to see if the solution improves further."
        )


if __name__ == "__main__":
    main()
