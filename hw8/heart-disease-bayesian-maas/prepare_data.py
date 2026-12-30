from pathlib import Path

import polars as pl

HEART_SCHEMA: dict[str, pl.DataType] = {
    "age": pl.Int32(),
    "sex": pl.Int32(),
    "cp": pl.Int32(),
    "trestbps": pl.Float64(),
    "chol": pl.Float64(),
    "fbs": pl.Int32(),
    "restecg": pl.Int32(),
    "thalach": pl.Float64(),
    "exang": pl.Int32(),
    "oldpeak": pl.Float64(),
    "slope": pl.Int32(),
    "ca": pl.Int32(),
    "thal": pl.Int32(),
    "target": pl.Int32(),
}


def prepare_dataset(
    raw_path: str = "data/heart.csv",
    out_path: str = "data/processed/heart_clean.parquet",
) -> None:
    df = (
        pl.read_csv(raw_path, schema_overrides=HEART_SCHEMA)
        .unique(maintain_order=True)
        .filter(
            pl.col("age").is_between(18, 120)
            & pl.col("sex").is_in([0, 1])
            & pl.col("target").is_in([0, 1])
            & (pl.col("thalach") > 0)
        )
    )

    assert df.null_count().to_numpy().sum() == 0, "Обнаружены пропуски после валидации схемы!"
    assert df.height > 200, f"Слишком мало строк после очистки: {df.height}"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"[OK] Датасет типизирован и сохранен в {out_path} (строк: {df.height})")


if __name__ == "__main__":
    prepare_dataset()
