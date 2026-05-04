import os

from datasets import load_dataset

from .config import MAX_SEQ_LENGTH, TRAIN_DATA_PATH, TEST_DATA_PATH


def load_training_data(train_path, test_path):
    """Load and validate training data"""
    print(f"\n[DATA] Loading training data from:")
    print(f"  - Train: {train_path}")
    print(f"  - Test: {test_path}")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data not found: {test_path}")

    train_dataset = load_dataset("csv", data_files={"train": train_path}, split="train")
    test_dataset = load_dataset("csv", data_files={"test": test_path}, split="test")

    print(f"\n[DATA] Dataset loaded:")
    print(f"  - Training samples: {len(train_dataset)}")
    print(f"  - Test samples: {len(test_dataset)}")

    label_counts = {}
    for i in range(4):
        label_counts[i] = sum(1 for d in train_dataset if d["label"] == i)
    print(f"  - Label distribution: {label_counts}")

    return train_dataset, test_dataset


def tokenize_function(examples, tokenizer):
    """Tokenize URLs for model input"""
    return tokenizer(examples["url"], truncation=True, max_length=MAX_SEQ_LENGTH)