from pathlib import Path
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "results" / "improvement" / "datasets" / "train_behavior.csv"

TRAINING_RESULTS_DIR = PROJECT_ROOT / "results" / "improvement" / "training_results"
MODELS_DIR = PROJECT_ROOT / "results" / "improvement" / "models"

TRAINING_RESULTS_PATH = TRAINING_RESULTS_DIR / "ncf_training_results.csv"
MODEL_PATH = MODELS_DIR / "ncf_model.pt"
USER_ENCODER_PATH = MODELS_DIR / "ncf_user_encoder.joblib"
PRODUCT_ENCODER_PATH = MODELS_DIR / "ncf_product_encoder.joblib"

BEHAVIOR_FEATURE_COLUMNS = [
    "discount_sensitivity",
    "preferred_category",
    "preferred_store",
    "is_preferred_category",
]

REQUIRED_COLUMNS = ["user_id", "product_id", "bought"] + BEHAVIOR_FEATURE_COLUMNS

EMBEDDING_DIM = 32
BATCH_SIZE = 1024
MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 0.001
VALIDATION_SIZE = 0.20
RANDOM_STATE = 42
DROPOUT = 0.2


class BehaviorAwareNCF(nn.Module):
    def __init__(self, num_users, num_products, behavior_feature_count):
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, EMBEDDING_DIM)
        self.product_embedding = nn.Embedding(num_products, EMBEDDING_DIM)

        self.network = nn.Sequential(
            nn.Linear(EMBEDDING_DIM * 2 + behavior_feature_count, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(32, 1),
        )

    def forward(self, user_index, product_index, behavior_features):
        user_vector = self.user_embedding(user_index)
        product_vector = self.product_embedding(product_index)
        combined_features = torch.cat(
            [user_vector, product_vector, behavior_features], dim=1
        )
        return self.network(combined_features).squeeze(1)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_required_columns(data):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]

    if missing_columns:
        print(f"Error: missing required columns: {missing_columns}")
        raise ValueError(f"Missing required columns: {missing_columns}")


def load_training_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    check_required_columns(data)

    for column in BEHAVIOR_FEATURE_COLUMNS + ["bought"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0)

    user_encoder = LabelEncoder()
    product_encoder = LabelEncoder()

    user_indices = user_encoder.fit_transform(data["user_id"].astype(str))
    product_indices = product_encoder.fit_transform(data["product_id"].astype(str))
    behavior_features = data[BEHAVIOR_FEATURE_COLUMNS].astype("float32").values
    labels = data["bought"].astype("float32").values

    return user_indices, product_indices, behavior_features, labels, user_encoder, product_encoder


def create_data_loaders(user_indices, product_indices, behavior_features, labels):
    stratify_values = labels if len(np.unique(labels)) > 1 else None

    train_idx, validation_idx = train_test_split(
        np.arange(len(labels)),
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    train_dataset = TensorDataset(
        torch.tensor(user_indices[train_idx], dtype=torch.long),
        torch.tensor(product_indices[train_idx], dtype=torch.long),
        torch.tensor(behavior_features[train_idx], dtype=torch.float32),
        torch.tensor(labels[train_idx], dtype=torch.float32),
    )

    validation_dataset = TensorDataset(
        torch.tensor(user_indices[validation_idx], dtype=torch.long),
        torch.tensor(product_indices[validation_idx], dtype=torch.long),
        torch.tensor(behavior_features[validation_idx], dtype=torch.float32),
        torch.tensor(labels[validation_idx], dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    return (
        train_loader,
        validation_loader,
        len(train_dataset),
        len(validation_dataset),
    )


def train_one_epoch(model, train_loader, loss_function, optimizer, device):
    model.train()
    total_loss = 0
    total_rows = 0

    for user_index, product_index, behavior_features, labels in train_loader:
        user_index = user_index.to(device)
        product_index = product_index.to(device)
        behavior_features = behavior_features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(user_index, product_index, behavior_features)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = len(labels)
        total_loss += loss.item() * batch_size
        total_rows += batch_size

    return total_loss / total_rows


def evaluate_model(model, validation_loader, loss_function, device):
    model.eval()
    total_loss = 0
    total_rows = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for user_index, product_index, behavior_features, labels in validation_loader:
            user_index = user_index.to(device)
            product_index = product_index.to(device)
            behavior_features = behavior_features.to(device)
            labels = labels.to(device)

            logits = model(user_index, product_index, behavior_features)
            loss = loss_function(logits, labels)
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).int()

            batch_size = len(labels)
            total_loss += loss.item() * batch_size
            total_rows += batch_size

            all_labels.extend(labels.cpu().numpy().astype(int))
            all_predictions.extend(predictions.cpu().numpy().astype(int))

    validation_loss = total_loss / total_rows
    validation_f1 = f1_score(all_labels, all_predictions, zero_division=0)

    return validation_loss, validation_f1


def save_model(model, num_users, num_products):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": num_users,
            "num_products": num_products,
            "embedding_dim": EMBEDDING_DIM,
            "behavior_feature_columns": BEHAVIOR_FEATURE_COLUMNS,
            "hidden_layers": [64, 32],
            "dropout": DROPOUT,
        },
        MODEL_PATH,
    )


def main():
    set_random_seed(RANDOM_STATE)
    TRAINING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    (
        user_indices,
        product_indices,
        behavior_features,
        labels,
        user_encoder,
        product_encoder,
    ) = load_training_data()

    (
        train_loader,
        validation_loader,
        train_row_count,
        validation_row_count,
    ) = create_data_loaders(user_indices, product_indices, behavior_features, labels)

    num_users = len(user_encoder.classes_)
    num_products = len(product_encoder.classes_)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("NCF training setup")
    print(f"Number of users: {num_users}")
    print(f"Number of products: {num_products}")
    print(f"Total rows: {len(labels)}")
    print(f"Training rows: {train_row_count}")
    print(f"Validation rows: {validation_row_count}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Max epochs: {MAX_EPOCHS}")
    print(f"Dropout: {DROPOUT}")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")

    model = BehaviorAwareNCF(
        num_users=num_users,
        num_products=num_products,
        behavior_feature_count=len(BEHAVIOR_FEATURE_COLUMNS),
    ).to(device)

    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_validation_loss = float("inf")
    best_validation_f1 = 0
    best_model_state = None
    epochs_without_improvement = 0
    training_history = []
    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, loss_function, optimizer, device
        )
        validation_loss, validation_f1 = evaluate_model(
            model, validation_loader, loss_function, device
        )

        training_time_seconds = time.time() - start_time
        stopped_early = False
        best_validation_f1 = max(best_validation_f1, validation_f1)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model_state = {
                key: value.cpu().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            stopped_early = True

        training_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_f1": validation_f1,
                "training_time_seconds": training_time_seconds,
                "stopped_early": stopped_early,
            }
        )

        print(
            f"Epoch {epoch}/{MAX_EPOCHS} - train_loss: {train_loss:.4f} - "
            f"validation_loss: {validation_loss:.4f} - "
            f"validation_f1: {validation_f1:.4f}"
        )

        if stopped_early:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    total_training_time = time.time() - start_time

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    save_model(model, num_users, num_products)
    joblib.dump(user_encoder, USER_ENCODER_PATH)
    joblib.dump(product_encoder, PRODUCT_ENCODER_PATH)
    pd.DataFrame(training_history).to_csv(TRAINING_RESULTS_PATH, index=False)

    print("\nNCF training summary")
    print(f"Number of users: {num_users}")
    print(f"Number of products: {num_products}")
    print(f"Best validation F1: {best_validation_f1:.4f}")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Total training time seconds: {total_training_time:.2f}")
    print(f"Training results output: {TRAINING_RESULTS_PATH}")
    print(f"Model output: {MODEL_PATH}")
    print(f"User encoder output: {USER_ENCODER_PATH}")
    print(f"Product encoder output: {PRODUCT_ENCODER_PATH}")


if __name__ == "__main__":
    main()
