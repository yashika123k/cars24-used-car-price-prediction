# Used Car Price Analysis and Prediction (Cars24)

An end-to-end exploratory analysis and baseline price model for used cars listed on Cars24. The project looks at what drives resale price, cleans and engineers features, and trains a multivariate linear regression built from scratch with NumPy and gradient descent.

## Table of Contents
- [Objective](#objective)
- [Dataset](#dataset)
- [Approach](#approach)
- [Key Findings](#key-findings)
- [Model and Results](#model-and-results)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [License](#license)

## Objective
Understand which factors move the selling price of a used car, and build a baseline model that predicts price from a car's specifications, age, usage and seller details.

## Dataset
The data is a CSV of 13,986 used car listings with 11 columns and no missing values. Prices are in lakhs of rupees.

| Column | Description |
|---|---|
| full_name | Brand, model and variant in one string |
| selling_price | Target variable, in lakhs |
| year | Manufacturing year (1991 to 2021) |
| seller_type | Dealer, Individual or Trustmark Dealer |
| km_driven | Kilometres driven |
| fuel_type | Petrol, Diesel, CNG, LPG or Electric |
| transmission_type | Manual or Automatic |
| mileage | Fuel efficiency (km per litre) |
| engine | Engine capacity in cc |
| max_power | Maximum power |
| seats | Number of seats |

The file is not stored in this repository. The notebook downloads it from Google Drive (see [How to Run](#how-to-run)).

## Approach
1. **Data inspection.** Check shape, types, ranges and obvious quality issues.
2. **Target analysis.** Study the right-skewed price distribution and cap the top 0.06% of cars (above 100 lakh) instead of dropping them.
3. **Data quality checks.** Investigate 118 cars with zero mileage and 3 electric cars with unusually high mileage values.
4. **Correlation analysis.** Compare Pearson and Spearman correlations and review a pairplot.
5. **Categorical analysis.** Split the car name into make and model, and compare price across seller type, fuel type, seats and brand using log-scale boxplots.
6. **Feature engineering.** Create vehicle age, one-hot encode categories, target-encode make and model, and scale features.
7. **Pipeline.** Package preparation into `preprocess` and `feature_engineering` functions.
8. **Modelling.** Train multivariate linear regression with gradient descent (learning rate 0.1, 500 iterations) and evaluate with R-squared and adjusted R-squared.

## Key Findings
- Selling price is heavily right-skewed: the mean (about 7.38 lakh) is well above the median (5.10 lakh).
- Maximum power and engine size are the strongest numeric correlates of price (max power: 0.76 Pearson, 0.71 Spearman).
- Year relates to price non-linearly: 0.30 under Pearson but 0.55 under Spearman.
- Newer cars sell for more. Kilometres driven and higher km per litre are associated with lower prices.
- Brand matters a great deal. Luxury makes sit far above mass-market ones, and Maruti alone accounts for about 28% of listings.
- Dealers list at higher prices than individuals, diesel cars cost more than petrol, and automatic cars cost more than manual.
- Fuel types such as CNG, LPG and electric, and several brands, have very few listings, so conclusions about them are indicative only.

## Model and Results
| Metric | Value |
|---|---|
| R-squared | 0.9465 |
| Adjusted R-squared | 0.9464 |
| Training rows | 13,868 (after removing zero-mileage cars) |
| Features | 17 (plus an intercept) |

Gradient descent converges within the first few dozen iterations and training takes roughly a quarter of a second.

These scores should be read as an optimistic estimate. See the next section.

## Limitations and Next Steps
**Limitations**
- The model is scored on the same data it was trained on. There is no hold-out set.
- The make and model encodings use selling price computed over the whole dataset, so target information leaks into the features. The encoded model feature correlates 0.97 with price and carries the largest weight.
- `year` and `age` are perfectly collinear, and some dummy columns are near mirror images of each other.
- The age reference year differs between the exploration (fixed at 2020) and the pipeline (current year).
- Some outliers are not handled, such as extreme kilometres driven values and zero engine values.

**Next steps**
1. Add a train and test split or k-fold cross-validation, and report RMSE and MAE in lakhs.
2. Compute encodings on training data only, with smoothing for rare models.
3. Remove one of `year` or `age`, and model log price to reduce skew.
4. Handle remaining outliers and fix the reference year for age.
5. Compare against regularised linear models and tree-based models such as random forest or gradient boosting.

## Repository Structure
```
cars24-price-prediction/
|-- notebooks/
|   |-- Cars_24_Study.ipynb    Full analysis and model
|-- data/                      Place the downloaded CSV here (git-ignored)
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- README.md
```

## How to Run

### Option 1: Google Colab (recommended)
1. Upload `notebooks/Cars_24_Study.ipynb` to Google Colab.
2. Run the cells in order. The notebook downloads the dataset with `gdown` and reads it from `/content/`.

### Option 2: Local machine
1. Clone the repository and install dependencies:
   ```bash
   git clone <your-repository-url>
   cd cars24-price-prediction
   pip install -r requirements.txt
   ```
2. Download the dataset into the project folder:
   ```bash
   gdown 18QuoyuqmNKmR9mba5he4ojPc4KzkIs3t
   ```
3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook notebooks/Cars_24_Study.ipynb
   ```
4. The notebook reads the file from `/content/train-cars24-car-price.csv` in the first load cell and from `train-cars24-car-price.csv` in the pipeline cell. When running locally, update these paths to wherever you saved the CSV.

## Tech Stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn (MinMaxScaler only), Jupyter.


