
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Step 1: Loading in the dataset

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("=== DATASET INFORMATION ===")
print(f"Total samples: {len(X)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Step 2: Training the clean model

clean_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

clean_model.fit(X_train, y_train)

clean_predictions = clean_model.predict(X_test)

clean_accuracy = accuracy_score(
    y_test, clean_predictions
)

clean_f1 = f1_score(
    y_test, clean_predictions, average="macro"
)

print("\n=== CLEAN MODEL ===")
print(f"Accuracy: {clean_accuracy:.4f}")
print(f"Macro-F1: {clean_f1:.4f}")

# Step 3: Simulating the data poisoning

poison_rate = 0.10

rng = np.random.default_rng(42)

y_poisoned = y_train.copy()

num_poisoned = round(
    len(y_train) * poison_rate
)

poisoned_indices = rng.choice(
    len(y_train),
    size=num_poisoned,
    replace=False
)

# Flip the selected binary labels
y_poisoned[poisoned_indices] = (
    1 - y_poisoned[poisoned_indices]
)

print("\n=== DATA POISONING ATTACK ===")
print(f"Poisoning rate: {poison_rate * 100}%")
print(f"Number of poisoned samples: {num_poisoned}")

# Step 4: Training the poisoned model


poisoned_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

poisoned_model.fit(X_train, y_poisoned)

poisoned_predictions = poisoned_model.predict(X_test)

poisoned_accuracy = accuracy_score(
    y_test, poisoned_predictions
)

poisoned_f1 = f1_score(
    y_test, poisoned_predictions, average="macro"
)

print("\n=== POISONED MODEL ===")
print(f"Accuracy: {poisoned_accuracy:.4f}")
print(f"Macro-F1: {poisoned_f1:.4f}")

# Step 5: Comparing the results

results = pd.DataFrame({
    "Scenario": [
        "Clean Training",
        "Poisoned Training (10%)"
    ],
    "Accuracy": [
        clean_accuracy,
        poisoned_accuracy
    ],
    "Macro-F1": [
        clean_f1,
        poisoned_f1
    ]
})

print("\n=== EXPERIMENT RESULTS ===")
print(results.to_string(index=False))

accuracy_change = (
    poisoned_accuracy - clean_accuracy
) * 100

print(
    f"\nAccuracy change: "
    f"{accuracy_change:+.2f} percentage points"
)


# Step 6: Visualizing the results


plt.figure(figsize=(8, 5))

bars = plt.bar(
    results["Scenario"],
    results["Accuracy"]
)

plt.ylim(0, 1.08)
plt.ylabel("Accuracy")
plt.title("Impact of 10% Data Poisoning")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.015,
        f"{height:.3f}",
        ha="center"
    )
# Saving the experiment results
results.to_csv(
    "experiment_results.csv",
    index=False
)

# Saving and displaying the graph
plt.tight_layout()
plt.savefig("accuracy_comparison.png", dpi=300)
plt.show()

print("\nExperiment completed successfully!")
