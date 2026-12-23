# Sifatcoder-square-one
Chess player Elo prediction using machine learning, feature engineering and stacked ensembles.

# IITG.ai Square One Recruitment 2026

## Author

- **Name:** Sifat Monga
- **Roll Number:** 260101092
- **Department:** Computer Science and Engineering
- **Institution:** Indian Institute of Technology Guwahati

# Task 1: Chess Player Elo Prediction

## Problem Statement

The objective of this project is to predict the Elo ratings of White and Black players using their chess move sequences and available game metadata, without using an external chess engine.

## Final Results

| Metric | Result |
|---|---:|
| Median baseline MAE | 246.47 |
| Final validation MAE | 156.4741 |
| Public Kaggle MAE | 156.28569 |
| Leaderboard rank at submission | 20 |
| Reduction in validation MAE | 36.52% |

## Dataset and Preprocessing

The original training dataset consisted of 144,134 games, while the test dataset contained 7,366 games.

The following data-cleaning operations were performed:

- Standardization of inconsistent game results and time controls.
- Identification and handling of corrupted Elo ratings.
- Investigation and resolution of duplicate game records.
- Validation of UCI moves using python-chess.
- Reconstruction of standardized SAN move sequences.
- Calculation of game length from the number of plies.
- Recovery of missing results wherever the board outcome was determinable.

After cleaning, the data was divided into an 80:20 training-validation split using random seed 42.

## Feature Engineering

### Game and Player Features

- Game result and time control
- Number of moves
- Player-specific piece movement frequencies
- Captures, checks and promotions
- Castling behaviour
- Opening sequences

### Board-Based Features

- Material balance
- Hanging-piece indicators
- Centre control
- King pressure
- Mobility

These features were extracted using python-chess without using an external chess engine.

### Move Sequence Features

UCI and SAN move sequences were represented using:

- Unigrams, bigrams and trigrams
- Separate White, Black and combined move sequences
- Position-aware and phase-aware tokens
- TF-IDF vectorization
- Truncated SVD for dimensionality reduction

The combined sparse N-gram representation contained 150,000 features.

## Model Experimentation

| Model | Approach | Validation MAE |
|---|---|---:|
| 0 | Median baseline | 246.47 |
| 1 | Basic CatBoost | 242.28 |
| 2 | Player-specific move features | 201.56 |
| 3 | Opening patterns | ~176.38 |
| 4 | Board-based features | 171.40 |
| 5 | Standalone N-gram Ridge | 184.92 |
| 6 | Ridge-CatBoost ensemble | 164.34 |
| 7 | Context-aware N-gram ensemble | 162.27 |
| 8 | Average/difference Elo experiments | 162.12 |
| 9 | Hybrid Ridge ensemble | 161.54 |
| 10 | Increased CatBoost depth | 161.64 |
| 11 | Stacking ensemble | 156.88 |
| 12 | SVD-enhanced stacking ensemble | 156.54 |
| 13 | LightGBM stacking (standalone) | 160.68 |
| 14 | Reduced learning rate ensemble | **156.47** |

Model 3's score is provisional. Some approaches, such as increased tree depth and LightGBM stacking, did not improve the best existing ensemble.

## Final Model Architecture

The final approach uses Ridge regression to learn from sparse move-sequence features and numerical chess statistics.

Three-fold out-of-fold Ridge predictions were generated to train a CatBoost stacking model without feeding it direct in-sample Ridge predictions.

The final submission combines four components:

| Ensemble Component | Weight |
|---|---:|
| Reduced learning rate stacking | 35% |
| SVD-enhanced stacking | 32.5% |
| Original stacking | 29.25% |
| Hybrid Ridge ensemble | 3.25% |

## Key Observations

- Opening patterns and player-specific features produced substantial improvements over the initial baseline.
- Context-aware N-grams provided complementary information to CatBoost.
- Regularization significantly affected Ridge regression performance.
- Stacking provided a greater improvement than repeatedly tuning tree depth or learning rate.
- The median absolute Elo difference between opponents in the training split was only 20 points.

Consequently, predicting the same Elo for both players performed slightly better on the validation data and was adopted for the final submission.

## Repository Structure

- `task1/solution.ipynb` — Complete EDA, data cleaning, feature engineering, training and evaluation.
- `task1/submission.csv` — Final selected Kaggle submission.
- `task1/requirements.txt` — Python package dependencies.

## Reproduction

1. Obtain the original competition dataset from Kaggle.
2. Install the dependencies listed in `task1/requirements.txt`.
3. Configure the dataset paths in `task1/solution.ipynb`.
4. Execute the notebook cells in order.

The notebook was developed using Kaggle Notebooks.

## Limitations and Future Improvements

- Repeated model selection on the same validation set may introduce optimistic validation estimates.
- Rule-based board features do not provide the accuracy of chess-engine evaluations.
- Predicting identical Elo ratings may be less effective for unusually mismatched opponents.
- Further work could investigate alternative sequence representations and additional independent validation.

## Acknowledgements

AI assistance was taken during development for programming syntax, debugging, feature-engineering discussions and model implementation. 
