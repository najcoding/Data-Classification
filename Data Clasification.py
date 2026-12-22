import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load your dataset (replace 'dataset.csv' and 'target_column' with your actual names)
df = pd.read_csv('dataset.csv')
X = df.drop(columns=['target_column'])
y = df['target_column']

# 2. Identify numerical and categorical columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object', 'category']).columns

# 3. Create preprocessing pipelines
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  # Fill missing numbers
    ('scaler', StandardScaler()),  # Standardize features
])

cat_pipeline = Pipeline([
    (
        'imputer',
        SimpleImputer(strategy='most_frequent'),
    ),  # Fill missing categories
    (
        'encoder',
        OneHotEncoder(handle_unknown='ignore'),
    ),  # Convert text to binary columns
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols),
])

# 4. Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Combine preprocessing and classification model into one pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42)),
])

# 6. Train and evaluate
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f'Accuracy: {accuracy_score(y_test, y_pred):.2f}')
print(classification_report(y_test, y_pred))