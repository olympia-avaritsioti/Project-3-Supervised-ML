# Third-project
Dataset source:([https://www.kaggle.com/datasets/vincentcornlius/sales-orders/data](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/data))

Team: Riders of the Storm
Avaritsioti Olympia, Zervos Theologos,Zippidis Georgios , Samara Georgia

Scope: 3nd Project of Bootcamp Data Science at Big Blue Data Academy

Predicting Rain Tomorrow in Australia 
PROJECT OVERVIEW This project aims to answer the core traveler's question: "Will it rain tomorrow?" (Yes/No) .
This binary prediction is vital for planning outdoor routes, packing appropriate gear, and avoiding costly cancellations.

1. Data: The dataset comes from a freenium download on the web.Kaggle

2. Data Cleaning & feature engineering process:

3.EDA:
  Features Used: Humidity, pressure, cloud cover, wind speed/direction, temperature, sunshine, and solar exposure.
  Exclusions: Location was removed to improve generality. RainToday/Rainfall were excluded to avoid persistence shortcuts.
  Preparation:- Missing data points were filled using linear interpolation between adjacent observations.
              -  9am/3pm readings were averaged into daily means.

4. Data after EDA:
  Features: 11 variables including atmospheric signals and seasonality.
  Class Balance: 78% No Rain (Majority) vs 22% Rain Tomorrow (Minority).
  Balancing: SMOTE (Synthetic Minority Oversampling Technique) was applied only to the training set.
  Split: Random stratified (75/25) to preserve class balance.
<img width="907" height="692" alt="image" src="https://github.com/user-attachments/assets/1074ee31-5976-4542-87d3-c4b11e72db61" />


6. MODEL PERFORMANCE 

Three models were compared: Logistic Regression, Random Forest, and Gradient Boosting.
Winner Model: Random Forest 
        Balanced Accuracy: 77% 
        Macro F1: 72% 
        Rain=Yes Recall: 77% 
Note: We prioritized Minority-class recall (Rain=Yes) because for travelers, catching actual rain days matters most.

7.	EXPLAINABILITY (SHAP ANALYSIS)
Using SHAP values, we identified the key risk drivers:
•	Higher Rain Probability: Higher humidity, more cloud cover, and stronger wind gusts.
•	Lower Rain Probability: Higher pressure and more sunshine.

8.	INSTALLATION & REQUIREMENTS
To run the analysis, the following Python libraries are required:
import pandas as pd
import numpy as np
import scipy

#for plotting
import seaborn as sns
import matplotlib.pyplot as plt

#for modeling
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report 
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, f1_score

9.	LIMITATIONS & FUTURE STEPS
•	Current Limitations: Random split (not time-based) and location removal.
•	Future Improvements: Time-based validation, probability calibration, and testing persistence features. 
