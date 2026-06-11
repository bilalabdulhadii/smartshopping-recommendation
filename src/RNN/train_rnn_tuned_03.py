from train_rnn_tuned_01 import run_tuned_rnn


if __name__ == "__main__":
    run_tuned_rnn(
        run_name="run_03",
        learning_rate=0.001,
        hidden_size=128,
        dropout=0.2,
        seed=7,
        max_epochs=20,
        early_stopping_patience=3,
    )
