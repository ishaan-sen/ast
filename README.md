# Florida win probability from a latent-strength model

A Bayesian state-space model of Florida football. Florida's strength is a hidden quantity that drifts from game to game and partially carries over between seasons.

---

The model code is contained inside `model1_core.py`.
- The variable $x_t$ (`x_t`) tracks how much better Florida is, by points, compared to the average FBS team.
- For each sampled game, $x_t$ is tweaked by a small random amount.
- When a new season starts, $x_t$ is nudged by some amount (specified by $\rho$) towards the long-run strength level $\mu_F$
- To calculate a margin based on the strength $x_t$, the model uses the equation $\text{margin}=x_t-(\text{opp. prev-season SP+})k + hs + \epsilon_t$
	- $k$ - trustworthiness of opponent rating
	- $s$ - site: $1$ is home, $-1$ is away, $0$ is neutral
	- $h$ - home-field advantage
	- $\epsilon_t$ - noise

The main orchestration occurs in `model_run.py`. It loads and preprocesses the input data, runs the model, then writes output to `./output/`

The file `model1_plots.py` generates some useful statistics graphics.

## Usage
`pip install numpy pandas matplotlib`
`python model1_run.py .`

#### Output
All outputs are placed in `./output/`:
- `results.txt` contains the full statistics report in plaintext.
- `parameter_summary.csv` contains the parameter table, showing what the inference model learned through its training iterations.
- `game_predictions.csv` shows data for every completed game.
- `upcoming_predictions.csv` shows predictions for non-completed games.
- `figures/` contains PNG files visualizing various data from the run.
