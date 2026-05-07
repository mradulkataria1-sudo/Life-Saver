import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib

def remove_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]

def main():
    print("Loading dataset...")
    df = pd.read_csv('healthcare-dataset-stroke-data (1).csv')
    df = df.drop(columns=['id'])
    
    print("Cleaning data...")
    df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
    df = df.dropna()
    df = df[df['gender'] != 'Other']

    print("Removing outliers using IQR...")
    df = remove_outliers_iqr(df, 'bmi')
    df = remove_outliers_iqr(df, 'avg_glucose_level')

    X = df.drop(columns=['stroke'])
    y = df['stroke']

    numerical_features = ['age', 'avg_glucose_level', 'bmi']
    categorical_features = ['gender', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

    print("Creating preprocessing pipelines...")
    numeric_transformer = ImbPipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = ImbPipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training model with PCA and SMOTE...")
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('pca', PCA(n_components=0.95, random_state=42)),
        ('smote', SMOTE(random_state=42)),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=100))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("\\nAccuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\\n", classification_report(y_test, y_pred))

    joblib.dump(pipeline, 'stroke_pipeline.pkl')
    print("\\nModel pipeline saved to stroke_pipeline.pkl")

if __name__ == "__main__":
    main()
