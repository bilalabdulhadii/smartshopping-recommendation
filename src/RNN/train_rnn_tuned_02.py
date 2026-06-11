from train_rnn_tuned_01 import run_tuned_rnn


if __name__ == "__main__":
    run_tuned_rnn(
        run_name="run_02",
        learning_rate=0.0005,
        hidden_size=128,
        dropout=0.2,
        seed=42,
        max_epochs=20,
        early_stopping_patience=3,
    )
