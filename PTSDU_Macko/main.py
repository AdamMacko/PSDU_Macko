import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
import random

DATA_PATH = Path("data/Mobile Reviews Sentiment.csv")


def load_data():
    df = pd.read_csv(DATA_PATH)
    print("Počet riadkov:", len(df))
    print("Stĺpce:", df.columns.tolist())
    print("\nPrvých 3 riadky:")
    print(df.head(3)[["rating", "sentiment", "review_text"]])

    return df


def preprocess_data(df):
    # 1) vyhodime riadky bez textu alebo sentimentu
    df = df.dropna(subset=["review_text", "sentiment"]).copy()

    # 2) odstranime prazdne texty (len whitespace)
    df["review_text"] = df["review_text"].astype(str)
    df = df[df["review_text"].str.strip().str.len() > 0]

    # 3) nechame len anglicke recenzie
    if "language" in df.columns:
        df = df[df["language"] == "English"]

    # 4) nechame len tie tri zakladne triedy (pre istotu)
    allowed = ["Negative", "Neutral", "Positive"]
    df = df[df["sentiment"].isin(allowed)]

    print("Po prečistení:")
    print("Počet riadkov:", len(df))
    print(df["sentiment"].value_counts())

    return df


def train_test_split_data(df, test_size=0.2, random_state=42):
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["sentiment"],  # nech su triedy vzvazene
        random_state=random_state,
    )

    print("\nTrain size:", len(train_df))
    print("Test size:", len(test_df))

    print("\nTrain sentiment distribúcia:")
    print(train_df["sentiment"].value_counts(normalize=True).rename("proportion"))

    print("\nTest sentiment distribúcia:")
    print(test_df["sentiment"].value_counts(normalize=True).rename("proportion"))

    return train_df, test_df


LABEL2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

def prepare_hf_datasets(train_df, test_df, max_train_samples=3000):
    # nechame si len to, co potrebujeme
    train_df = train_df[["review_text", "sentiment"]].copy()
    test_df = test_df[["review_text", "sentiment"]].copy()

    # podvzorka treningu, aby trening nebol pomaly
    if len(train_df) > max_train_samples:
        per_class = max_train_samples // len(LABEL2ID)
        parts = []
        for s, group in train_df.groupby("sentiment"):
            parts.append(group.sample(n=min(len(group), per_class), random_state=42))
        train_df = pd.concat(parts)

    # sentiment -> cislo
    train_df["label"] = train_df["sentiment"].map(LABEL2ID)
    test_df["label"] = test_df["sentiment"].map(LABEL2ID)

    train_dataset = Dataset.from_pandas(train_df[["review_text", "label"]])
    test_dataset = Dataset.from_pandas(test_df[["review_text", "label"]])

    return train_dataset, test_dataset

def tokenize_function(examples, tokenizer, max_length=128):
    return tokenizer(
        examples["review_text"],
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1_macro}


def train_distilbert(train_dataset, test_dataset, output_dir="distilbert_sentiment"):
    model_name = "distilbert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # tokenizacia datasetov
    train_tok = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer), batched=True
    )
    test_tok = test_dataset.map(
        lambda x: tokenize_function(x, tokenizer), batched=True
    )

    # Trainer chce stlpec "labels"
    train_tok = train_tok.rename_column("label", "labels")
    test_tok = test_tok.rename_column("label", "labels")

    # zbytocne veci prec
    train_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    test_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=16,  # batch size na trenovanie
        per_device_eval_batch_size=32,  # batch size na evaluaciu
        learning_rate=5e-5,
        weight_decay=0.01,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=test_tok,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # --- trening ---
    trainer.train()

    # vyhodnotenie na test sete
    preds_output = trainer.predict(test_tok)
    preds = preds_output.predictions.argmax(axis=-1)
    labels = preds_output.label_ids

    print("\nKonečné metriky na test sete:")
    print("Accuracy:", accuracy_score(labels, preds))
    print("F1-macro:", f1_score(labels, preds, average="macro"))
    print("\nClassification report:")
    print(classification_report(labels, preds, target_names=["Negative", "Neutral", "Positive"]))

    # sanity check: random baseline
    shuffled = labels.copy()
    np.random.shuffle(shuffled)
    print("\nSanity check – náhodne pomiešané labely:")
    print("Accuracy (random baseline):", accuracy_score(labels, shuffled))

    # sanity check: ukazka 5 náhodných predikcii
    print("\nUkážka 5 náhodných predikcií:")
    idxs = random.sample(range(len(labels)), 5)
    for i in idxs:
        print("---")
        print("Text:", test_dataset[i]["review_text"])
        print("Gold:", ID2LABEL[int(labels[i])], " Pred:", ID2LABEL[int(preds[i])])

    # ulozenie modelu
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


def export_llm_sample(test_df, n_samples=50, random_state=42):
    sample = test_df.sample(n=n_samples, random_state=random_state)[["review_text", "sentiment"]]
    sample.to_csv("llm_sample.csv", index=False, encoding="utf-8")
    print("Uložil som llm_sample.csv so :", len(sample), "riadkami.")


if __name__ == "__main__":
    df = load_data()
    df = preprocess_data(df)
    train_df, test_df = train_test_split_data(df)

    if "review_id" in df.columns:
        common_ids = set(train_df["review_id"]) & set(test_df["review_id"])
        print("\nSpoločné review_id v train a test:")
        print("Počet spoločných:", len(common_ids))

    export_llm_sample(test_df, n_samples=50)
