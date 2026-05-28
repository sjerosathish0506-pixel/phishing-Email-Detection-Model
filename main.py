import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

from dataset import generate_synthetic_data
from model import build_pipeline

def plot_confusion_matrix(y_true, y_pred, output_path='confusion_matrix.png'):
    """ Plots and saves the confusion matrix """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Safe', 'Phishing'], 
                yticklabels=['Safe', 'Phishing'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nConfusion matrix saved to {output_path}")

def main():
    print("1. Generating dataset...")
    # Generate 2000 samples for robust training
    df = generate_synthetic_data(num_samples=2000)
    print(f"Dataset generated. Shape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts(normalize=True)}")
    
    print("\n2. Splitting data...")
    X = df['text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n3. Building and training the model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    
    print("\n4. Evaluating the model...")
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Model Results ---")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))
    
    # Plotting
    plot_confusion_matrix(y_test, y_pred)

if __name__ == "__main__":
    main()
