import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ===============================
# === CONFIG ===================
# ===============================
LOG_DIR = "/home/servml/Документы/code/Yaroslav/deformable_stripnet/out/logs/"  # 🔁 замените на ваш путь

MODELS = {
    "StripNet (Frozen)": {
        "train": "stripnet_freeze_train.txt",
        "test": "stripnet_freeze_test.txt",
    },
    "StripNet (Unfrozen)": {
        "train": "stripnet_unfreeze_train.txt",
        "test": "stripnet_unfreeze_test.txt",
    },
    "StripNet-DCN": {
        "train": "stripnet_dcn_train.txt",
        "test": "stripnet_dcn_test.txt",
    },
}

OUT_DIR = os.path.join(LOG_DIR, "plots_seaborn_bw")
os.makedirs(OUT_DIR, exist_ok=True)

# ===============================
# === LOAD DATA ================
# ===============================
def load_log(path, model_name, mode):
    df = pd.read_csv(
        path, sep="\t", header=None, names=["epoch", "loss", "f1", "top1", "top5"]
    )
    df["model"] = model_name
    df["mode"] = mode  # train/test
    return df

frames = []
for model_name, files in MODELS.items():
    for mode, filename in files.items():
        full_path = os.path.join(LOG_DIR, filename)
        if os.path.exists(full_path):
            frames.append(load_log(full_path, model_name, mode))
        else:
            print(f"⚠️ Missing file: {full_path}")

df_all = pd.concat(frames, ignore_index=True)

# ===============================
# === STYLE SETTINGS ===========
# ===============================
sns.set_theme(style="whitegrid", font_scale=1.1)
sns.set_palette("gray")  # grayscale for print

# ===============================
# === PLOT FUNCTION ============
# ===============================
def plot_metric(df, metric, ylabel, title):
    plt.figure(figsize=(7, 5))
    ax = sns.lineplot(
        data=df,
        x="epoch",
        y=metric,
        hue="model",
        style="mode",
        dashes=True,
        linewidth=1.6,
    )

    plt.title(title, fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend(title="", fontsize=9)
    plt.grid(True, linestyle=":", linewidth=0.6, color="gray")

    fname = os.path.join(OUT_DIR, f"{metric}_comparison_bw.png")
    plt.tight_layout()
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved: {fname}")

# ===============================
# === GENERATE ALL GRAPHS ======
# ===============================
plot_metric(df_all, "loss", "Cross-Entropy Loss", "Loss Comparison (UCMerced)")
plot_metric(df_all, "f1", "F1 Score (Weighted)", "F1-score Comparison (UCMerced)")
plot_metric(df_all, "top1", "Top-1 Accuracy", "Top-1 Accuracy Comparison (UCMerced)")
plot_metric(df_all, "top5", "Top-5 Accuracy", "Top-5 Accuracy Comparison (UCMerced)")

print("📊 All Seaborn plots saved to:", OUT_DIR)
