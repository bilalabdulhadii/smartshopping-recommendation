import glob
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder

from utils import load_data_from_folder, pool_max


warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RNN_INPUT_DIR = PROJECT_ROOT / "results" / "feature_engineering" / "processed_users"
TUNED_RESULTS_DIR = PROJECT_ROOT / "results" / "rnn_gru_tuned"


class MLP(torch.nn.Module):
    def __init__(self, dims):
        super(MLP, self).__init__()
        self.layers = []
        for k in range(len(dims) - 1):
            self.layers.append(torch.nn.Linear(dims[k], dims[k + 1]))
            self.layers.append(torch.nn.ReLU())
        self.layers = torch.nn.Sequential(*self.layers)

    def forward(self, x):
        return self.layers(x)


class RNN_recommender(torch.nn.Module):
    def __init__(self, n_input, n_products, n_embedding, n_rnn_layers, n_classes, dropout, device):
        super(RNN_recommender, self).__init__()
        self.n_products = n_products
        self.n_embedding = n_embedding
        self.n_rnn_layers = n_rnn_layers
        self.dropout = dropout
        self.device = device
        self.encode = torch.nn.Embedding(n_products, n_embedding, padding_idx=0)
        self.pool = pool_max
        self.embed_mlp = MLP(dims=[n_input, n_embedding])
        self.rnn1 = torch.nn.GRU(
            n_embedding,
            n_embedding,
            n_rnn_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.rnn2 = torch.nn.GRU(
            n_embedding,
            n_embedding,
            n_rnn_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.concat_mlp = MLP(dims=[2 * n_embedding, n_embedding])
        self.class_weights = torch.nn.Parameter(
            torch.randn(size=(n_embedding, n_classes)),
            requires_grad=True,
        )

    def forward(self, seqs, neg_labels=None):
        embed_seqs = []
        lens = []
        if neg_labels is not None:
            neg_labels_order = neg_labels["product_ids"].values.astype(np.int32)

        for order_id, seq in seqs:
            pos_labels = seq.iloc[:, 1].values.astype(np.int32)
            if neg_labels is not None:
                neg_labels_order = np.setdiff1d(neg_labels_order, pos_labels)
                product_ids = torch.LongTensor(
                    np.concatenate([pos_labels, neg_labels_order])
                ).to(self.device)
                features = np.concatenate(
                    [
                        seq.iloc[:, 2:].values.astype(np.float32),
                        neg_labels[
                            neg_labels["product_ids"].isin(neg_labels_order)
                        ].iloc[:, 2:].values.astype(np.float32),
                    ],
                    0,
                )
            else:
                product_ids = torch.LongTensor(pos_labels).to(self.device)
                features = seq.iloc[:, 2:].values.astype(np.float32)

            features = self.embed_mlp(torch.FloatTensor(features).to(self.device))
            embedding = self.encode(product_ids)
            features = self.concat_mlp(torch.cat([features, embedding], -1))

            embed_seqs.append(features)
            lens.append(features.shape[0])

        padded_embed_seqs = torch.nn.utils.rnn.pad_sequence(embed_seqs, batch_first=True)
        packed_embed_seqs = torch.nn.utils.rnn.pack_padded_sequence(
            padded_embed_seqs,
            lens,
            enforce_sorted=False,
            batch_first=True,
        )

        hidden1 = self.init_hidden(len(padded_embed_seqs))
        output, h_u = self.rnn1(packed_embed_seqs, hidden1)
        output, h_u = self.rnn2(output, h_u)
        dynamic_user, _ = torch.nn.utils.rnn.pad_packed_sequence(
            output,
            batch_first=True,
        )
        return dynamic_user, h_u

    def init_hidden(self, batch_size):
        weight = next(self.parameters()).data
        return weight.new(self.n_rnn_layers, batch_size, self.n_embedding).zero_()

    def cce_loss(self, seqs, dynamic_user, neg_labels, ys, neg_ys):
        loss = 0.0
        criterion = torch.nn.CrossEntropyLoss()
        embed_product = torch.einsum("ijk,kl->ijl", dynamic_user, self.class_weights)

        for t, ((order_id, seq), (_, y)) in enumerate(zip(seqs, ys)):
            pos_labels = y.iloc[:, 2].values.astype(np.float32).astype(np.int32)
            neg_labels_order = np.zeros(
                shape=(len(embed_product[t]) - pos_labels.shape[0])
            ).astype(np.int32)

            y_true = torch.LongTensor(
                np.concatenate([pos_labels, neg_labels_order])
            ).to(self.device)
            y_pred = embed_product[t]
            loss += criterion(y_pred, y_true)

        return loss / float(len(seqs))

    def predict(self, seqs, dynamic_user, ys):
        embed_product = torch.einsum("ijk,kl->ijl", dynamic_user, self.class_weights)
        y_true_acc = []
        y_pred_acc = []

        for t, ((order_id, seq), (_, y)) in enumerate(zip(seqs, ys)):
            n_T = len(seq)
            y_true = y.iloc[:, -1].values.astype(np.int32)
            y_pred = embed_product[t, :n_T].detach().cpu().numpy().argmax(1)
            y_true_acc.append(y_true)
            y_pred_acc.append(y_pred)

        return y_true_acc, y_pred_acc


def wrap_X(X, order_ids, product_ids, enc, split=True):
    product_ids = enc.transform(product_ids.reshape(-1, 1))
    X = pd.DataFrame(
        np.concatenate([order_ids.reshape(-1, 1), product_ids, X], 1)
    )
    cols = list(X.columns)
    cols[:2] = ["order_ids", "product_ids"]
    X.columns = cols

    if split:
        negative_X = X[X["order_ids"] == 99999999]
        positive_X = X[X["order_ids"] != 99999999]
        return positive_X, negative_X

    return X


def wrap_y(y, order_ids, product_ids, enc, split=True):
    product_ids = enc.transform(product_ids.reshape(-1, 1))
    y = pd.DataFrame(
        np.concatenate([order_ids.reshape(-1, 1), product_ids, y.reshape(-1, 1)], 1)
    )
    cols = list(y.columns)
    cols[:2] = ["order_ids", "product_ids"]
    y.columns = cols

    if split:
        negative_y = y[y["order_ids"] == 99999999]
        positive_y = y[y["order_ids"] != 99999999]
        return positive_y, negative_y

    return y


def train_one_user(
    directory,
    filename,
    learning_rate,
    hidden_size,
    dropout,
    device,
    max_epochs,
    early_stopping_patience,
):
    (
        X_train,
        X_test,
        y_train,
        y_test,
        moyenne_taille_paniers,
        df_X_test,
        dataset_test_diminue,
        y_test2,
        order_ids_train,
        order_ids_test,
        product_ids_train,
        product_ids_test,
    ) = load_data_from_folder(directory, filename)

    n_products = np.unique(np.concatenate([product_ids_train, product_ids_test])).shape[0]
    n_classes = np.max(np.concatenate([y_train, y_test])).item() + 1

    enc = OrdinalEncoder()
    enc.fit(np.concatenate([product_ids_train, product_ids_test]).reshape(-1, 1))

    del X_test["product_id"], X_test["store_id"]
    X_train_pos, X_train_neg = wrap_X(
        X_train,
        order_ids_train,
        product_ids_train,
        enc,
        split=True,
    )
    X_test = wrap_X(X_test, order_ids_test, product_ids_test, enc, split=False)
    y_train_pos, y_train_neg = wrap_y(
        y_train,
        order_ids_train,
        product_ids_train,
        enc,
        split=True,
    )
    y_test = wrap_y(y_test, order_ids_test, product_ids_test, enc, split=False)

    n_input = X_train_pos.shape[-1] - 2
    n_rnn_layers = 1

    model = RNN_recommender(
        n_input=n_input,
        n_products=n_products,
        n_embedding=hidden_size,
        n_rnn_layers=n_rnn_layers,
        n_classes=n_classes,
        dropout=dropout,
        device=device,
    ).to(device)
    model.train()

    opt = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    seqs_train = X_train_pos.groupby(["order_ids"])
    best_loss = float("inf")
    epochs_without_improvement = 0

    for i in range(max_epochs):
        features, hidden = model(seqs_train, X_train_neg)
        cce_loss = model.cce_loss(
            seqs_train,
            features,
            X_train_neg,
            y_train_pos.groupby(["order_ids"]),
            y_train_neg,
        )
        cce_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        loss_value = cce_loss.detach().item()
        print(f"Epoch {i + 1}/{max_epochs} - loss: {loss_value:.3f}")

        if loss_value < best_loss:
            best_loss = loss_value
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= early_stopping_patience:
            print(f"Early stopping for user {filename} at epoch {i + 1}")
            break

    seqs_test = X_test.groupby(["order_ids"])
    features, hidden = model(seqs_test, None)
    y_true_acc, y_pred_acc = model.predict(
        seqs_test,
        features,
        y_test.groupby(["order_ids"]),
    )

    f1_score_avg = 0.0
    for y_true, y_pred in zip(y_true_acc, y_pred_acc):
        f1_score_avg += f1_score(y_true, y_pred, average="macro")
    f1_score_avg = f1_score_avg / len(y_true_acc)

    return f1_score_avg


def get_user_jobs():
    user_jobs = []

    for directory in sorted(glob.glob(str(RNN_INPUT_DIR / "*"))):
        if os.path.isdir(directory):
            for filename in sorted(os.listdir(directory)):
                if Path(directory).name == "g1" and filename == "1":
                    continue

                user_path = Path(directory) / filename
                if user_path.is_dir():
                    user_jobs.append((directory, filename))

    return user_jobs


def load_existing_scores(output_path):
    if output_path.exists():
        scores = pd.read_csv(output_path)
        scores["user_id"] = scores["user_id"].astype(str)
        return scores

    return pd.DataFrame(columns=["user_id", "cluster_id", "f1_score"])


def run_tuned_rnn(
    run_name,
    learning_rate,
    hidden_size,
    dropout,
    seed,
    max_epochs,
    early_stopping_patience,
):
    start_time = time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_dir = TUNED_RESULTS_DIR / run_name
    output_path = output_dir / f"f1_score_tuned_{run_name}.csv"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run name: {run_name}")
    print(f"Learning rate: {learning_rate}")
    print(f"Hidden size: {hidden_size}")
    print(f"Dropout: {dropout}")
    print(f"Seed: {seed}")
    print(f"Max epochs: {max_epochs}")
    print(f"Early stopping patience: {early_stopping_patience}")

    scores = load_existing_scores(output_path)
    completed_user_ids = set(scores["user_id"].astype(str))
    user_jobs = get_user_jobs()
    processed_users_this_run = 0
    run_label = run_name.replace("_", " ").title()

    for user_number, (directory, filename) in enumerate(user_jobs, 1):
        if str(filename) in completed_user_ids:
            print(f"Skipping already completed user: {filename}")
            continue

        print(f"{run_label} - user {user_number}/{len(user_jobs)} - user_id: {filename}")

        f1_score_avg = train_one_user(
            directory,
            filename,
            learning_rate,
            hidden_size,
            dropout,
            device,
            max_epochs,
            early_stopping_patience,
        )

        df_f1 = pd.DataFrame(
            {
                "user_id": [str(filename)],
                "cluster_id": [Path(directory).name],
                "f1_score": [f1_score_avg],
            }
        )
        scores = pd.concat([scores, df_f1], ignore_index=True)
        scores.to_csv(output_path, index=False)
        completed_user_ids.add(str(filename))
        processed_users_this_run += 1

        print(f"User {filename} F1-score: {f1_score_avg}")
        print("Saved partial result.")

    mean_f1_score = scores["f1_score"].mean()

    total_training_time = time.time() - start_time

    print(f"Run name: {run_name}")
    print(f"Number of processed users: {len(scores)}")
    print(f"New users processed this run: {processed_users_this_run}")
    print(f"Mean F1-score: {mean_f1_score}")
    print(f"Output file path: {output_path}")
    print(f"Total training time: {total_training_time} seconds")


if __name__ == "__main__":
    run_tuned_rnn(
        run_name="run_01",
        learning_rate=0.0005,
        hidden_size=64,
        dropout=0.1,
        seed=42,
        max_epochs=20,
        early_stopping_patience=3,
    )
