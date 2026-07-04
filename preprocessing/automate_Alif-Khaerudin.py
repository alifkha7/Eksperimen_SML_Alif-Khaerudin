import os
import argparse
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def main():
    parser = argparse.ArgumentParser(description="Automate Data Preprocessing for Telco Customer Churn")
    parser.add_argument("--input", type=str, default="../customer_churn_raw.csv", help="Path to raw CSV file")
    parser.add_argument("--output-dir", type=str, default="customer_churn_preprocessing", help="Directory to save preprocessed data")
    args = parser.parse_args()

    print(f"Loading data from {args.input}...")
    df = pd.read_csv(args.input)

    # Clean TotalCharges
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan).astype(float)

    # Split features and target
    X = df.drop(columns=['CustomerID', 'Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})

    num_cols = ['Tenure', 'MonthlyCharges', 'TotalCharges']
    cat_cols = [col for col in X.columns if col not in num_cols]

    # Preprocessing pipelines
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    print("Splitting data into train/test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Fitting preprocessor and transforming data...")
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)

    # Reconstruct DataFrame with feature names
    encoded_cat_features = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(cat_cols)
    all_features = num_cols + list(encoded_cat_features)

    train_preprocessed_df = pd.DataFrame(X_train_preprocessed, columns=all_features)
    train_preprocessed_df['Churn'] = y_train.values

    test_preprocessed_df = pd.DataFrame(X_test_preprocessed, columns=all_features)
    test_preprocessed_df['Churn'] = y_test.values

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save datasets
    train_path = os.path.join(args.output_dir, 'train_preprocessed.csv')
    test_path = os.path.join(args.output_dir, 'test_preprocessed.csv')
    train_preprocessed_df.to_csv(train_path, index=False)
    test_preprocessed_df.to_csv(test_path, index=False)
    
    # Save the fitted preprocessor pipeline as artifact for inference
    preprocessor_path = os.path.join(args.output_dir, 'preprocessor.pkl')
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)

    print(f"Preprocessed train dataset saved to: {train_path}")
    print(f"Preprocessed test dataset saved to: {test_path}")
    print(f"Preprocessor object saved to: {preprocessor_path}")

if __name__ == "__main__":
    main()
