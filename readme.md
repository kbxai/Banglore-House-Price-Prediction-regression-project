# Bangalore House Price Prediction

A machine learning project to predict house prices in Bangalore using ensemble regression models.

## Dataset

- **Training Data**: 10,000 properties
- **Test Data**: 3,320 properties
- **Features**: Location, size, area type, availability, total sqft, bathrooms, balconies

## Approach

### 1. Exploratory Data Analysis
- Analyzed price distribution (mean: 113.28 lakhs, median: 72 lakhs)
- Identified 1,185 unique locations with Whitefield being most common
- Found right-skewed price distribution with luxury segment outliers

### 2. Feature Engineering
- Extracted BHK count from size strings
- Created derived features: `sqft_per_bhk`, `bath_per_bhk`, `total_rooms`
- Generated location-based statistics: median price, price per sqft
- Encoded categorical variables with frequency and label encoding

### 3. Models Trained
Evaluated 10 regression models including:
- Linear models (Ridge, Lasso, ElasticNet)
- Tree-based models (Random Forest, Gradient Boosting, Extra Trees)
- Instance-based (KNN)

### 4. Final Model
**Weighted Ensemble** combining:
- Random Forest (tuned)
- Gradient Boosting (tuned)

Applied log transformation to target variable to reduce skewness.

## Results

- **Final R² Score**: Achieved through ensemble model
- **Cross-validation**: 5-fold CV for robust evaluation
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV

## Files

- `train.csv` - Training dataset
- `test.csv` - Test dataset
- `submission.csv` - Final predictions

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
```

## Usage

Run the notebook cells sequentially to:
1. Load and explore the data
2. Engineer features
3. Train and evaluate models
4. Generate predictions
