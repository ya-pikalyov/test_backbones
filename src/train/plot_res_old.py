
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional


def plot_loss_from_txt(
    train_file: str | Path,
    test_file: str | Path,
    lr_file: Optional[str | Path] = None,
    *,
    delimiter: str = r"\s+",
    header: Optional[int] = None,
    epoch_col: int = 0,
    loss_col: int = 1,
    lr_col: int = 1,
    save_path: Optional[str | Path] = None,
):
    """
    Visualise training and testing loss curves (and optional LR) with Seaborn.

    Parameters
    ----------
    train_file : str | Path
        Path to meta_stripnet_small.txt   (epoch, train_loss, ...).
    test_file  : str | Path
        Path to meta_stripnet_small_test.txt (epoch, test_loss, ...).
    lr_file    : str | Path | None
        Path to meta_lr_stripnet_small.txt (epoch, lr) for secondary axis.
    delimiter  : str
        Separator understood by pandas; default r"\s+" handles whitespace.
    header     : int | None
        Row to use as column names.  None → files lack header lines.
    epoch_col  : int
        Index of the epoch column in all three logs.
    loss_col   : int
        Index of the loss column in train / test logs.
    lr_col     : int
        Index of the learning-rate column in lr_file.
    save_path  : str | Path | None
        If given, the plot is written to this path; else shown interactively.
    """
    # ---------- load ----------
    train_df = pd.read_csv(
        train_file, sep=delimiter, header=header, usecols=[epoch_col, loss_col],
        names=["epoch", "train_loss"] if header is None else None
    )
    test_df = pd.read_csv(
        test_file, sep=delimiter, header=header, usecols=[epoch_col, loss_col],
        names=["epoch", "test_loss"] if header is None else None
    )

    merged = pd.merge(train_df, test_df, on="epoch", how="inner")

    if lr_file:
        lr_df = pd.read_csv(
            lr_file, sep=delimiter, header=header, usecols=[epoch_col, lr_col],
            names=["epoch", "lr"] if header is None else None
        )
        merged = pd.merge(merged, lr_df, on="epoch", how="left")

    # ---------- tidy for Seaborn ----------
    long_df = merged.melt(
        id_vars="epoch",
        value_vars=["train_loss", "test_loss"],
        var_name="Phase",
        value_name="Loss"
    )
    long_df["Phase"] = long_df["Phase"].map({"train_loss": "Train", "test_loss": "Test"})

    # ---------- plot ----------
    sns.set(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.lineplot(
        data=long_df,
        x="epoch",
        y="Loss",
        hue="Phase",
        marker="o",
        linewidth=2,
        ax=ax
    )

    ax.set_title("Training vs Testing Loss", fontsize=16)
    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.legend(title="Phase", fontsize=12, title_fontsize=13)

    # optional LR curve
    if lr_file and "lr" in merged.columns:
        ax2 = ax.twinx()
        sns.lineplot(
            data=merged,
            x="epoch",
            y="lr",
            color="gray",
            linestyle="--",
            label="Learning Rate",
            ax=ax2
        )
        ax2.set_ylabel("Learning Rate", fontsize=14)
        ax2.legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved → {save_path}")
    else:
        plt.show()


# ---------------- example CLI ----------------
if __name__ == "__main__":

    ppath = '/home/servml/Документы/code/drone_angle_height_all/out/stripnet_small_384_robust_with_fds/meta/'

    plot_loss_from_txt(
        train_file=f"{ppath}meta_stripnet_small.txt",
        test_file=f"{ppath}meta_stripnet_small_test.txt",
        lr_file=f"{ppath}meta_lr_stripnet_small.txt",
        delimiter=r"\s+",
        header=None,        # change to 0 if your files have header rows
        save_path=None       # e.g., "loss_plot.png"
    )

