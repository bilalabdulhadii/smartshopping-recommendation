# SmartShopping Recommendation Project

This project contains a shopping recommendation workflow built around user purchase history, product information, clustering, classic machine learning models, and RNN-GRU based modeling.

The code is organized so the project can be set up from a clean checkout, the dataset can be added locally, and the main scripts can be run step by step.

The dataset, generated outputs, and local reports are not included in the repository. They are kept outside Git because they are large and can be regenerated locally.

## Dataset

Download the dataset from Google Drive:

https://drive.google.com/file/d/1q-LkWMx5ar-OGlPPLFwSDi-IbLe7ZaIo/view?usp=sharing

After downloading and extracting it, place the dataset in the project root using this structure:

```text
smartshopping/
└── data/
    ├── 752/
    │   ├── train.csv
    │   └── test.csv
    ├── 804/
    │   ├── train.csv
    │   └── test.csv
    └── ...
```

Each user folder should contain:

```text
train.csv
test.csv
```

The `data/` folder is ignored by Git, so it must be added manually after cloning the project.

## Project Structure

```text
smartshopping/
├── src/
│   ├── check_dataset.py
│   ├── clustering/
│   ├── feature_engineering/
│   ├── ml_algorithms/
│   ├── RNN/
│   └── improvement/
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Source Code Folders

`src/check_dataset.py` checks that the dataset is available and has the expected user-folder structure.

`src/clustering/` contains the clustering step used to group users.

`src/feature_engineering/` contains the feature preparation step used before model training.

`src/ml_algorithms/` contains the classic machine learning scripts, including models such as Decision Tree, Random Forest, Gradient Boosting, XGBoost, CatBoost, Naive Bayes, SVM, Logistic Regression, MLP, and the added Extra Trees experiment.

`src/RNN/` contains the RNN-GRU workflow and tuned RNN-GRU experiment scripts.

`src/improvement/` contains a separate methodology called **Behavior-Aware Top-K Grocery Recommendation**. This workflow is different from the main methodology. It builds behavior features such as discount sensitivity, preferred category, and preferred store, then prepares data for Top-K recommendation experiments.

## Local Output Folders

These folders are created locally while running the project:

```text
data/
results/
reports/
```

They are ignored by Git.

`data/` stores the downloaded dataset.

`results/` stores generated files such as processed datasets, model outputs, metrics, and experiment outputs.

`reports/` can be used for local notes, summaries, and terminal logs.

## Environment Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Project

Run commands from the project root.

Start by checking the dataset:

```bash
python src/check_dataset.py
```

Then run the project steps in order, depending on the workflow you want to use:

```text
1. Dataset check
2. Clustering
3. Feature engineering
4. Classic machine learning models
5. RNN-GRU models
6. Optional extra experiments
```

The exact scripts are kept inside the matching folders under `src/`.

## Notes

- The dataset is not included in this repository.
- Generated results are not included in this repository.
- Local reports are not included in this repository.
- Virtual environments and training logs are not included in this repository.
- The project should be run from the root folder so the relative paths work correctly.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## Email Me

If this project helped you, or you want to collaborate, email me at:

**<a href="mailto:bilalabdulhadi88@gmail.com">bilalabdulhadi88@gmail.com</a>**

---

> Website [@bilalabdulhadi.com](https://bilalabdulhadi.com/) &nbsp;&middot;&nbsp;
> GitHub [@bilalabdulhadii](https://github.com/bilalabdulhadii/) &nbsp;&middot;&nbsp;
> LinkedIn [@bilalabdulhadii](https://www.linkedin.com/in/bilalabdulhadii/)
