from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(name="utrinsight-clean", help="UTR-Insight clean-room implementation")


@app.command()
def inspect_checkpoint(
    checkpoint: Path = typer.Option(..., help="Path to checkpoint file"),
    output: Optional[Path] = typer.Option(None, help="Output TSV path"),
) -> None:
    from utrinsight_clean.checkpoint import run_checkpoint_inspection
    from utrinsight_clean.logging_utils import setup_logging

    setup_logging()
    df = run_checkpoint_inspection(checkpoint, output)
    if output is None:
        typer.echo(df.to_string(index=False))


@app.command()
def predict(
    input: Path = typer.Option(..., help="Input CSV path"),
    checkpoint: Path = typer.Option(..., help="Checkpoint path"),
    output: Path = typer.Option(..., help="Output CSV path"),
    sequence_column: str = typer.Option("sequence", help="Sequence column name"),
    id_column: str = typer.Option("sequence_id", help="ID column name"),
    batch_size: int = typer.Option(32, help="Batch size"),
    device: str = typer.Option("cpu", help="Device (cpu/cuda)"),
    include_input_columns: bool = typer.Option(False, help="Include input CSV columns"),
) -> None:
    import pandas as pd

    from utrinsight_clean.logging_utils import setup_logging
    from utrinsight_clean.predict import Predictor

    setup_logging()
    predictor = Predictor.from_checkpoint(checkpoint, device=device)

    df_in = pd.read_csv(input)
    sequences = df_in[sequence_column].tolist()
    results = predictor.predict_sequences(sequences, batch_size=batch_size)

    if include_input_columns:
        for col in df_in.columns:
            if col not in results.columns:
                results[col] = df_in[col].values[: len(results)]

    results.to_csv(output, index=False)
    typer.echo(f"Saved predictions to {output}")


@app.command()
def embed(
    input: Path = typer.Option(..., help="Input CSV path"),
    checkpoint: Path = typer.Option(..., help="Checkpoint path"),
    output: Path = typer.Option(..., help="Output Parquet path"),
    sequence_column: str = typer.Option("sequence", help="Sequence column name"),
    id_column: str = typer.Option("sequence_id", help="ID column name"),
    batch_size: int = typer.Option(32, help="Batch size"),
    device: str = typer.Option("cpu", help="Device (cpu/cuda)"),
    layer: str = typer.Option("pooled", help="Embedding layer"),
) -> None:
    import pandas as pd

    from utrinsight_clean.logging_utils import setup_logging
    from utrinsight_clean.predict import Predictor

    setup_logging()
    predictor = Predictor.from_checkpoint(checkpoint, device=device)

    df_in = pd.read_csv(input)
    sequences = df_in[sequence_column].tolist()

    results = predictor.embed_sequences(sequences, batch_size=batch_size, layer=layer)
    results.to_parquet(output, index=False)
    typer.echo(f"Saved embeddings to {output}")


@app.command()
def train_mrl(
    config: Path = typer.Option(..., help="Training config TOML path"),
) -> None:
    from utrinsight_clean.config import AppConfig
    from utrinsight_clean.logging_utils import setup_logging
    from utrinsight_clean.train import Trainer

    setup_logging()
    app_config = AppConfig.from_toml(config)
    trainer = Trainer(app_config)
    output_dir = trainer.fit()
    typer.echo(f"Training complete. Output: {output_dir}")


@app.command()
def prepare_mrl_data(
    input: Path = typer.Option(..., help="Raw MPRA CSV path"),
    output: Path = typer.Option(..., help="Output standard CSV path"),
    sequence_column: str = typer.Option("sequence", help="Sequence column name"),
    mrl_column: Optional[str] = typer.Option(None, help="Existing MRL column name"),
    bin_columns: Optional[str] = typer.Option(None, help="Comma-separated bin column names"),
    ribosome_counts: Optional[str] = typer.Option(None, help="Comma-separated ribosome counts"),
    total_reads_column: str = typer.Option("total_reads", help="Total reads column"),
    dataset_name: str = typer.Option("unknown", help="Dataset name"),
) -> None:
    import pandas as pd

    from utrinsight_clean.logging_utils import setup_logging

    setup_logging()
    df = pd.read_csv(input)

    result = pd.DataFrame()
    result["sequence_id"] = [f"{dataset_name}_{i}" for i in range(len(df))]
    result["sequence"] = df[sequence_column].values

    if mrl_column and mrl_column in df.columns:
        result["mrl"] = df[mrl_column].values
    elif bin_columns and ribosome_counts:
        bins = bin_columns.split(",")
        counts = [float(c) for c in ribosome_counts.split(",")]
        bin_data = df[bins].values
        totals = bin_data.sum(axis=1)
        totals[totals == 0] = 1
        relative = bin_data / totals[:, None]
        result["mrl"] = (relative * counts).sum(axis=1)
    else:
        typer.echo("Error: specify --mrl-column or --bin-columns + --ribosome-counts")
        raise typer.Exit(1)

    if total_reads_column in df.columns:
        result["total_reads"] = df[total_reads_column].values

    result["dataset_name"] = dataset_name
    result["source_file"] = str(input)

    result.to_csv(output, index=False)
    typer.echo(f"Saved {len(result)} rows to {output}")


@app.command()
def split_mrl_data(
    input: Path = typer.Option(..., help="Prepared CSV path"),
    output_dir: Path = typer.Option(..., help="Output directory"),
    strategy: str = typer.Option("paper_mrl", help="Split strategy"),
    dataset_column: str = typer.Option("dataset_name", help="Dataset column"),
    total_reads_column: str = typer.Option("total_reads", help="Total reads column"),
) -> None:
    import pandas as pd

    from utrinsight_clean.logging_utils import setup_logging
    from utrinsight_clean.splits import paper_mrl_split, random_split

    setup_logging()
    df = pd.read_csv(input)
    output_dir.mkdir(parents=True, exist_ok=True)

    if strategy == "paper_mrl":
        splits = paper_mrl_split(df, dataset_column, total_reads_column)
    elif strategy == "random":
        splits = random_split(df)
    else:
        typer.echo(f"Unknown strategy: {strategy}")
        raise typer.Exit(1)

    for name, split_df in splits.items():
        out_path = output_dir / f"{name}.csv"
        split_df.to_csv(out_path, index=False)
        typer.echo(f"{name}: {len(split_df)} rows -> {out_path}")


if __name__ == "__main__":
    app()
