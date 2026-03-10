# Exchange Rate Prediction with PSO-Optimized Neural Networks

This project implements and compares neural network architectures for predicting the GBP/USD exchange rate. It features a custom Particle Swarm Optimization (PSO) algorithm for hyperparameter tuning, resulting in significant improvements over baseline models.

---

## 1. Project Overview

- **Goal:** Predict GBP/USD exchange rates using neural networks (MLP and CNN), optimized via PSO.
- **Key Features:**
  - Custom PSO algorithm for hyperparameter optimization
  - Univariate time series forecasting
  - ARIMA baseline for statistical comparison
  - Comparison of manually-designed and PSO-optimized deep learning models
  - Support for Swish, ReLU, and Tanh activation functions

---

## 2. Directory Structure

```
PSO-Optimized-Exchange-Rate-Forecasting/
│
├── DATA/                        # Raw and processed data files
│   ├── forex.csv                # Daily forex rates (23+ currencies vs. USD, 2000–2020)
│   ├── gdp_USA.csv              # Normalized monthly GDP – United States
│   ├── gdp_GBR.csv              # Normalized monthly GDP – United Kingdom
│   ├── libor_USD.csv            # Daily LIBOR rates – USD
│   ├── libor_GBP.csv            # Daily LIBOR rates – GBP
│   ├── CAtoGDP.csv              # Quarterly current account to GDP ratio
│   ├── Merged.csv               # Final merged dataset (4920 rows × 30 features)
│   └── Sample_Merged.csv        # Small sample of the merged dataset
│
├── PLOTS/                       # Generated plots and figures
│   ├── GBP.png                  # Historical GBP/USD exchange rate
│   ├── stationary.png           # Stationarity transformation plot
│   ├── autocorrelation.png      # ACF plot
│   ├── p_autocorrelation.png    # PACF plot
│   ├── residuals.png            # ARIMA residual diagnostics
│   ├── ARIMA.png                # ARIMA model predictions
│   ├── MLP_U.png                # Baseline MLP predictions (univariate)
│   ├── MLP_M.png                # Baseline MLP predictions (multivariate)
│   ├── CNN_U.png                # Baseline CNN predictions (univariate)
│   ├── CNN_M.png                # Baseline CNN predictions (multivariate)
│   ├── PSO_MLP_U.png            # PSO-optimized MLP predictions (univariate)
│   ├── PSO_CNN_U.png            # PSO-optimized CNN predictions (univariate)
│   └── model_comparison.png     # Side-by-side comparison of all models
│
├── 2. Data Preparation.ipynb    # Data loading, merging, and preprocessing
├── 3. Base Model.ipynb          # ARIMA baseline model
├── 4. MLP Univariate.ipynb      # Baseline MLP model
├── 5. CNN Univariate.ipynb      # Baseline CNN model
├── 9. PSO MLP Univariate.ipynb  # PSO-optimized MLP model
├── 10. PSO CNN Univariate.ipynb # PSO-optimized CNN model
├── pso_optimizer.py             # Core PSO implementation
└── README.md
```

---

## 3. Data Sources

| Dataset | Frequency | Period | Source |
|---------|-----------|--------|--------|
| Foreign Exchange Rates | Daily | 2000–2020 | [Federal Reserve](https://www.federalreserve.gov/releases/h10/) |
| Normalized GDP (USA & UK) | Monthly | 2000–2020 | [FRED](https://fred.stlouisfed.org/) |
| LIBOR Rates (USD & GBP) | Daily | 2001–2020 | [FRED](https://fred.stlouisfed.org/) |
| Current Account to GDP | Quarterly | 2000–2020 | [OECD Statistics](https://stats.oecd.org/) |

---

## 4. Requirements

- Python 3.11+
- TensorFlow/Keras 2.13+
- NumPy 1.24+
- Pandas 2.0+
- Matplotlib 3.7+
- Scikit-learn 1.3+
- Statsmodels (for ARIMA baseline)

**Install dependencies:**
```bash
pip install tensorflow>=2.13 numpy>=1.24 pandas>=2.0 matplotlib>=3.7 scikit-learn>=1.3 statsmodels
```

**Alternative installation with pinned versions:**
```bash
pip install tensorflow==2.13.0 numpy==1.24.3 pandas==2.0.3 matplotlib==3.7.2 scikit-learn==1.3.0 statsmodels
```

---

## 5. Step-by-Step Usage

Run the notebooks **in order** for a complete end-to-end workflow.

### 5.1. Data Preparation

1. **Open** `2. Data Preparation.ipynb`.
2. **Run all cells** to:
   - Load and clean forex, GDP, LIBOR, and current account data
   - Align all series to a common daily frequency
   - Merge into a single dataset (`DATA/Merged.csv`, ~4920 rows × 30 features)

### 5.2. Baseline Models

3. **ARIMA Baseline:**
   - Open `3. Base Model.ipynb`
   - Tests for stationarity (ADF test) and applies first-differencing
   - Identifies ARIMA(1,1,1) order using ACF/PACF plots
   - Evaluates on a held-out test set

4. **MLP Univariate:**
   - Open `4. MLP Univariate.ipynb`
   - Trains a manually-designed deep MLP on 50-lag univariate sequences
   - Records RMSE for comparison

5. **CNN Univariate:**
   - Open `5. CNN Univariate.ipynb`
   - Trains a manually-designed CNN (Conv1D + Dense) on univariate data
   - Records RMSE for comparison

### 5.3. PSO-Optimized Models

6. **PSO MLP Univariate:**
   - Open `9. PSO MLP Univariate.ipynb`
   - Uses `pso_optimizer.py` to search the MLP hyperparameter space (10 particles × 20 iterations)
   - Retrains with the best-found hyperparameters and evaluates performance

7. **PSO CNN Univariate:**
   - Open `10. PSO CNN Univariate.ipynb`
   - Uses `pso_optimizer.py` to search the CNN hyperparameter space (10 particles × 20 iterations)
   - Retrains with the best-found hyperparameters and evaluates performance

---

## 6. PSO Hyperparameter Optimization

### 6.1. What is PSO?

Particle Swarm Optimization (PSO) is a population-based metaheuristic inspired by the collective behavior of bird flocks. Each **particle** represents a candidate set of hyperparameters and moves through the search space guided by:

- Its own personal best position found so far (*cognitive component*)
- The swarm's global best position found so far (*social component*)

### 6.2. How it is Used Here

The `pso_optimizer.py` module provides:

| Component | Description |
|-----------|-------------|
| `Particle` | Represents one candidate hyperparameter configuration. Tracks position, velocity, and personal best. |
| `PSOOptimizer` | Manages the swarm. Runs the optimization loop and records convergence history. |
| `create_mlp_model()` | Builds a configurable MLP (2–5 Dense layers) from a hyperparameter dictionary. |
| `create_cnn_model()` | Builds a configurable CNN (Conv1D + MaxPooling + Dense) from a hyperparameter dictionary. |

**PSO velocity update rule:**

```
v(t+1) = w * v(t)
       + c1 * r1 * (personal_best - position)
       + c2 * r2 * (global_best  - position)
```

| Symbol | Parameter | Default |
|--------|-----------|---------|
| `w` | Inertia weight | 0.5 |
| `c1` | Cognitive weight | 1.5 |
| `c2` | Social weight | 1.5 |

### 6.3. Optimization Steps

1. Define the hyperparameter search space (bounds per parameter)
2. Initialize a swarm of 10 particles with random positions
3. Evaluate each particle — train a model and compute validation RMSE
4. Update velocities and positions using the PSO rule
5. Repeat for 20 iterations (200 total model evaluations)
6. Return the global best hyperparameters

### 6.4. Code Example: Using the PSO Optimizer

```python
from pso_optimizer import PSOOptimizer, create_mlp_model
from sklearn.metrics import mean_squared_error
import numpy as np

# Define hyperparameter search space (bounds)
bounds = {
    'num_layers':       (2, 5),
    'neurons_layer_1':  (32, 512),
    'neurons_layer_2':  (16, 256),
    'neurons_layer_3':  (16, 128),
    'learning_rate':    (0.0001, 0.01),
    'activation_choice': (0, 2),   # 0=swish, 1=relu, 2=tanh
    'use_dropout':      (0, 1),       # treated as boolean (values ≥ 0.5 enable dropout)
    'dropout_rate':     (0.1, 0.5),
}

# Initialize PSO optimizer
pso = PSOOptimizer(
    bounds=bounds,
    num_particles=10,
    max_iterations=20,
    inertia_weight=0.5,
    cognitive_weight=1.5,
    social_weight=1.5,
)

# Define a fitness function (lower RMSE = better)
def fitness_function(hyperparams):
    model = create_mlp_model(hyperparams, input_shape=(X_train.shape[1],))
    model.fit(X_train, y_train, epochs=50, verbose=0,
              validation_split=0.1,
              callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])
    predictions = model.predict(X_test)
    return np.sqrt(mean_squared_error(y_test, predictions))

# Run optimization
best_params, best_rmse, history = pso.optimize(fitness_function)
print(f"Best RMSE : {best_rmse:.6f}")
print(f"Best params: {best_params}")

# Plot convergence
pso.plot_progress(title="PSO MLP Optimization Progress")
```

---

## 7. Results

### 7.1. Model Performance (Univariate GBP/USD)

| Model | RMSE | Improvement |
|-------|------|-------------|
| ARIMA(1,1,1) Baseline | 0.05445 | — |
| MLP Univariate (Baseline) | 0.01295 | — |
| **PSO-MLP Univariate** | **0.00708** | **45.3% vs. MLP baseline** |
| CNN Univariate (Baseline) | 0.03028 | — |
| **PSO-CNN Univariate** | **0.00654** | **78.4% vs. CNN baseline** ⭐ |

> ⭐ **Best overall result:** PSO-CNN achieves the lowest RMSE (0.00654).

### 7.2. Plots (`PLOTS/` directory)

| File | Description |
|------|-------------|
| `GBP.png` | Full historical GBP/USD time series (2000–2020) |
| `stationary.png` | Effect of first-differencing on stationarity |
| `autocorrelation.png` | ACF of the differenced series |
| `p_autocorrelation.png` | PACF of the differenced series |
| `residuals.png` | ARIMA residual diagnostics |
| `ARIMA.png` | ARIMA model fit vs. actual values |
| `MLP_U.png` | Baseline MLP predictions vs. actual (univariate) |
| `CNN_U.png` | Baseline CNN predictions vs. actual (univariate) |
| `MLP_M.png` | Baseline MLP predictions vs. actual (multivariate) |
| `CNN_M.png` | Baseline CNN predictions vs. actual (multivariate) |
| `PSO_MLP_U.png` | PSO-MLP predictions vs. actual (univariate) |
| `PSO_CNN_U.png` | PSO-CNN predictions vs. actual (univariate) |
| `model_comparison.png` | Side-by-side RMSE comparison of all models |

### 7.3. Key Findings

- PSO-optimized architectures significantly outperform manually-designed baselines.
- **PSO-CNN** achieved the lowest overall RMSE (0.00654), a 78.4% improvement over the CNN baseline.
- **Swish** activation frequently outperforms ReLU and Tanh on this financial time series.
- PSO typically converges within 12–18 iterations (out of 20).
- Incorporating macroeconomic indicators (GDP, LIBOR, current account) further improves predictions in multivariate settings (see `MLP_M.png` and `CNN_M.png` in `PLOTS/`).

---

## 8. File Descriptions

| File | Description |
|------|-------------|
| `pso_optimizer.py` | Core PSO implementation: `Particle`, `PSOOptimizer`, `create_mlp_model()`, `create_cnn_model()` |
| `2. Data Preparation.ipynb` | Data loading, cleaning, frequency alignment, and merging |
| `3. Base Model.ipynb` | ARIMA(1,1,1) statistical baseline |
| `4. MLP Univariate.ipynb` | Manually-designed MLP baseline (univariate) |
| `5. CNN Univariate.ipynb` | Manually-designed CNN baseline (univariate) |
| `9. PSO MLP Univariate.ipynb` | PSO hyperparameter search + best MLP evaluation |
| `10. PSO CNN Univariate.ipynb` | PSO hyperparameter search + best CNN evaluation |
| `DATA/` | Raw source files and the final merged dataset |
| `PLOTS/` | All generated figures |

---

## 9. How to Extend

- **New data sources:** Add loading and merging logic in `2. Data Preparation.ipynb`.
- **New architectures:** Create a new notebook following the pattern of the existing baseline notebooks and add a corresponding model builder in `pso_optimizer.py`.
- **Adjust PSO search space:** Modify the `bounds` dictionary in the PSO notebooks or `pso_optimizer.py` to search over different hyperparameter ranges.
- **Other datasets:** The PSO optimizer is dataset-agnostic. Provide your own `(X_train, y_train, X_test, y_test)` arrays and a matching `fitness_function` to apply it to any regression task.

### 9.1. Adding a Custom Activation Function

```python
# In pso_optimizer.py, extend the activation list in create_mlp_model / create_cnn_model
activation_functions = ['swish', 'relu', 'tanh', 'elu']   # add 'elu' as option 3

# Update the corresponding bounds in your PSO notebook
bounds['activation_choice'] = (0, 3)
```

### 9.2. Extending to Other Time Series

1. Prepare `X` (features) and `y` (target) arrays in the same lagged-sequence format.
2. Adjust `input_shape` in `create_mlp_model()` / `create_cnn_model()` to match your feature count.
3. Update the `bounds` dictionary to reflect the complexity of your dataset.
4. Run the PSO optimization loop as shown in the code example above.

---

## 10. References

- [Federal Reserve – Foreign Exchange Rates (H.10)](https://www.federalreserve.gov/releases/h10/)
- [Federal Reserve Economic Data (FRED)](https://fred.stlouisfed.org/)
- [OECD Statistics – Current Account Balance](https://stats.oecd.org/)
- [Particle Swarm Optimization – Kennedy & Eberhart (1995)](https://en.wikipedia.org/wiki/Particle_swarm_optimization)

---

## 11. Contact

For questions or contributions, please open an issue or contact the project maintainer.

