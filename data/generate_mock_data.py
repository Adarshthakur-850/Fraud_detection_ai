import pandas as pd
import numpy as np
import os

def generate_data(n_samples=10000, n_features=28, fraud_ratio=0.005):
    """
    Generates a synthetic dataset similar to the Kaggle Credit Card Fraud dataset.
    
    Args:
        n_samples (int): Number of transactions to generate.
        n_features (int): Number of PCA features (V1...V28).
        fraud_ratio (float): Percentage of fraudulent transactions.
        
    Returns:
        pd.DataFrame: The generated dataset.
    """
    print(f"Generating {n_samples} transactions with {fraud_ratio*100}% fraud ratio...")
    
    # 1. Generate 'Time' (simulated as seconds from start)
    # Poisson process arrival times or just random uniform for simplicity
    time = np.sort(np.random.uniform(0, 172800, n_samples)) # 2 days in seconds
    
    # 2. Generate 'Amount'
    # Log-normal distribution to mimic real transaction amounts (few large, many small)
    amount = np.random.lognormal(mean=2, sigma=1, size=n_samples)
    
    # 3. Generate 'Class' (0 = Legit, 1 = Fraud)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud
    
    # Create class labels
    classes = np.array([0] * n_legit + [1] * n_fraud)
    
    # Shuffle classes to mix them up initially, though we'll concat and shuffle later.
    # Actually, let's generate features based on class to ensure separability.
    
    # 4. Generate V1...V28 features
    # We'll make fraud cases have slightly different distributions
    
    # Legit transactions: Standard normal
    X_legit = np.random.normal(loc=0, scale=1, size=(n_legit, n_features))
    
    # Fraud transactions: Shifted mean and higher variance to make them detectable but tricky
    X_fraud = np.random.normal(loc=2, scale=1.5, size=(n_fraud, n_features))
    
    X = np.vstack([X_legit, X_fraud])
    
    # Create DataFrame
    cols = ['Time'] + [f'V{i}' for i in range(1, n_features + 1)] + ['Amount', 'Class']
    
    # Combine feature arrays
    # Timestamps are already sorted, but we need to shuffle the transactions in time? 
    # Usually datasets are time-ordered. Let's assign classes to indices first.
    
    # Better approach: 
    # 1. Create a DataFrame for everything.
    # 2. Shuffle row order (simulating random occurrence).
    # 3. Sort by Time (optional, but typical for this dataset).
    
    # Re-doing construction for easier alignment
    # Features V1-V28
    features = np.vstack([X_legit, X_fraud])
    
    # Amounts (Fraud might be higher or specific amounts, but let's keep random for now)
    # Let's make fraud amounts larger on average? Or smaller? Real fraud varies.
    # We'll stick to the lognormal we generated earlier, but split it.
    amount_legit = np.random.lognormal(mean=2, sigma=1, size=n_legit)
    amount_fraud = np.random.lognormal(mean=4, sigma=1.5, size=n_fraud) # Fraud amounts slightly higher/different
    amounts = np.concatenate([amount_legit, amount_fraud])
    
    # Classes
    labels = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])
    
    # Combine everything
    data_matrix = np.column_stack([features, amounts, labels])
    
    # Create DataFrame with placeholders (we'll add time later to ensure it's sorted if we want, or just random)
    df = pd.DataFrame(data_matrix, columns=[f'V{i}' for i in range(1, n_features + 1)] + ['Amount', 'Class'])
    
    # Add Time (independent of fraud status usually)
    df['Time'] = np.random.uniform(0, 172800, n_samples)
    df = df.sort_values('Time').reset_index(drop=True)
    
    # Reorder columns to match standard Kaggle dataset: Time, V1...V28, Amount, Class
    cols = ['Time'] + [f'V{i}' for i in range(1, n_features + 1)] + ['Amount', 'Class']
    df = df[cols]
    
    # Ensure Class is integer
    df['Class'] = df['Class'].astype(int)
    
    print("Dataset generated successfully.")
    print(df.head())
    print(df['Class'].value_counts())
    
    return df

if __name__ == "__main__":
    output_path = os.path.join(os.path.dirname(__file__), 'transactions.csv')
    df = generate_data(n_samples=50000, fraud_ratio=0.02) # Boosted fraud ratio slightly for better training in small mock
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
