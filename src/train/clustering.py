import os
import joblib
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score, adjusted_mutual_info_score, fowlkes_mallows_score,
    v_measure_score, silhouette_score, calinski_harabasz_score,
    davies_bouldin_score, pairwise_distances
)
import matplotlib.pyplot as plt
import umap
# import hdbscan  # optional if you later switch to HDBSCAN
# from inception_next_model import FeatureExtractor
import itertools
from tqdm import tqdm
import logging

from src.ds.ucmerced_ds_new_v2 import UCMercedDataset
from src.utils.utils_file_dir import get_proj_dir
from src.models.bb.FE import NewFeatureExtractor

# Configure global logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),  # print to console
        logging.FileHandler("clustering_pipeline.log", mode="a")  # save to file
    ]
)

logger = logging.getLogger(__name__)


def cluster_density(X, y_pred, metric='euclidean', agg=np.median, weighted=True, sample_limit=2000):
    """
    Вычисление плотности кластеров с учетом размера и устойчивости к выбросам.

    Parameters:
        X : np.ndarray — эмбеддинги (N, D)
        y_pred : np.ndarray — метки кластеров
        metric : str — метрика расстояния ('euclidean' или 'cosine')
        agg : функция — агрегатор (np.median или np.mean)
        weighted : bool — усреднять с учетом размера кластера
        sample_limit : int — максимум точек для оценки (ускорение больших кластеров)
    """
    unique_labels = np.unique(y_pred)
    densities = []
    weights = []

    for label in unique_labels:
        points = X[y_pred == label]
        n = len(points)
        if n <= 1:
            continue
        # подвыборка для больших кластеров
        if n > sample_limit:
            idx = np.random.choice(n, sample_limit, replace=False)
            points = points[idx]
        dists = pairwise_distances(points, metric=metric)
        # исключаем диагональ
        dists = dists[np.triu_indices_from(dists, k=1)]
        avg_dist = agg(dists)
        density = 1 / (1 + avg_dist)
        densities.append(density)
        weights.append(n if weighted else 1)

    if not densities:
        return 0.0

    # усреднение (взвешенное или простое)
    return np.average(densities, weights=weights)


EYE_CLASSES = [
    "No DR",  # 0
    "Mild DR",  # 1
    "Moderate DR",  # 2
    "Severe DR",  # 3
    "Proliferative DR"  # 4
]


class ClusteringPipeline:
    """
    UMAP + clustering pipeline for deep feature embeddings.

    Parameters
    ----------
    model_name : str
        Name of the backbone model whose features will be extracted.
    weights_path : str or Path
        Path to the pretrained weights of the backbone.
    save_dir : str or Path
        Directory where UMAP models, plots and metrics will be saved.
    h : int, default=384
        Input image height used to probe the feature extractor and when
        extracting dataset features.
    w : int, default=384
        Input image width used to probe the feature extractor and when
        extracting dataset features.
    batch_size : int, default=16
        Mini-batch size for the DataLoader during feature extraction.
    """

    def __init__(self, model_name: str, weights_path: str, save_dir: str,
                 h: int = 384, w: int = 384, batch_size: int = 16):
        self.model_name = model_name
        self.weights_path = weights_path
        self.save_dir = save_dir
        self.h = h
        self.w = w
        self.batch_size = batch_size

        self.device = get_device()
        # self.model_ext = FeatureExtractor(self.device,
        #                                   self.weights_path,
        #                                   self.model_name).to(self.device)
        self.model_ext = NewFeatureExtractor(self.device,
                                             self.weights_path,
                                             self.model_name).to(self.device)
        self.model_ext.eval()

        os.makedirs(os.path.join(self.save_dir, "vis"), exist_ok=True)

        self.umap_file = os.path.join(self.save_dir,
                                      f"umap_{self.model_name}.pkl")
        self.info_file = os.path.join(self.save_dir, "info_cluster.txt")

    # ------------------------------------------------------------------ #
    def extract_features(self, dataset, classes, use_cache=True):
        """
        Extract deep features from the given dataset.
        """

        feats_file = os.path.join(self.save_dir, f"features_{self.model_name}.npy")
        labels_file = os.path.join(self.save_dir, f"labels_{self.model_name}.npy")

        if use_cache and os.path.exists(feats_file) and os.path.exists(labels_file):
            logger.info(f"Loading cached features from {feats_file}")
            X = np.load(feats_file)
            y = np.load(labels_file)
            return X, y, classes

        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False
        )

        # determine feature dimensionality with dummy input
        dummy = torch.rand((1, 3, self.h, self.w), device=self.device)
        vec_size = self.model_ext(dummy).shape[-1]

        # создаём массивы ровно под весь датасет
        N = len(dataset)
        X = np.empty((N, vec_size), np.float32)
        y = np.empty(N, np.int32)

        i = 0
        for imgs, labels in tqdm(loader, desc="Extracting features", unit="batch"):
            with torch.no_grad():
                feats = self.model_ext(imgs.to(self.device))
                batch_size_actual = feats.shape[0]
                X[i:i + batch_size_actual] = feats.cpu().numpy().reshape(batch_size_actual, -1)
                y[i:i + batch_size_actual] = labels.cpu().numpy()
                i += batch_size_actual

        # --- Save to disk ---
        np.save(feats_file, X[:i])
        np.save(labels_file, y[:i])

        logger.info(f"Saved features to {feats_file}")
        logger.info(f"Saved labels to {labels_file}")

        return X[:i], y[:i], classes

    # ------------------------------------------------------------------ #
    def fit_umap(self, X, y):
        """
        Fit or load the base UMAP model for dimensionality reduction.
        """
        if not os.path.exists(self.umap_file):
            umap_model = umap.UMAP(random_state=42, verbose=True)
            umap_model.fit(X, y=y)
            joblib.dump(umap_model, self.umap_file)
        else:
            umap_model = joblib.load(self.umap_file)
        return umap_model

    @staticmethod
    def plot_umap_color(labels, embeddings, classes, img_path):
        """
        Color version (for digital viewing).
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(embeddings[:, 0], embeddings[:, 1],
                             c=labels, cmap="Spectral", s=10, alpha=0.8)
        cbar = plt.colorbar(scatter, ticks=range(len(classes)))
        cbar.set_ticklabels(classes)
        fig.savefig(img_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_umap_bw(labels, embeddings, classes, img_path):
        """
        Black/white marker version (for print).
        Uses only polygonal markers with black edges and white fill.
        """
        # Safe markers for B/W print (all polygonal)
        markers = itertools.cycle(('o', 's', '^', 'D', '*', 'P', 'v', '<', '>'))

        fig, ax = plt.subplots(figsize=(10, 6))

        for cls, marker in zip(np.unique(labels), markers):
            mask = labels == cls
            ax.scatter(
                embeddings[mask, 0],
                embeddings[mask, 1],
                marker=marker,
                facecolor='white',  # white fill
                edgecolor='black',  # black outline
                s=40,
                linewidth=0.8,
                label=classes[cls] if classes else str(cls)
            )

        ax.legend(title="Class", loc="best", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.savefig(img_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def evaluate_clusters(self, X, y_true, y_pred):
        """
        Compute clustering quality metrics and append to info_cluster.txt.
        """
        clustered = y_pred >= 0
        Xc, yc, yp = X[clustered], y_true[clustered], y_pred[clustered]

        metrics = dict(
            rand=adjusted_rand_score(yc, yp),
            mutual_info=adjusted_mutual_info_score(yc, yp),
            fowlkes=fowlkes_mallows_score(yc, yp),
            v_measure=v_measure_score(yc, yp),
            silhouette=silhouette_score(Xc, yp, metric='euclidean'),
            calinski=calinski_harabasz_score(Xc, yp),
            davies=davies_bouldin_score(Xc, yp),
            # density=np.sum(clustered) / Xc.shape[0]
            density=cluster_density(Xc, yp)
        )

        header = ("model_name\tval_rand_score\tval_mut_score\tval_fm\tval_v\t"
                  "val_sil\tval_ch\tval_db\tval_density_clusters\n")
        if not os.path.exists(self.info_file):
            with open(self.info_file, "w") as f:
                f.write(header)
        with open(self.info_file, "a") as f:
            f.write(f"{self.model_name}\t{metrics['rand']}\t{metrics['mutual_info']}\t"
                    f"{metrics['fowlkes']}\t{metrics['v_measure']}\t{metrics['silhouette']}\t"
                    f"{metrics['calinski']}\t{metrics['davies']}\t{metrics['density']}\n")

    # ------------------------------------------------------------------ #
    def run(self, dataset, classes):
        """
        Execute the complete pipeline on the given dataset.
        """
        logger.info("Extracting features...")
        X, y, classes = self.extract_features(dataset, classes)
        logger.info("Fitting base UMAP...")
        base_umap = self.fit_umap(X, y)
        umap_cluster = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=2, random_state=42).fit(X, y=y)

        logger.info("Transforming embeddings...")
        base_embeddings = base_umap.transform(X)
        cluster_embeddings = umap_cluster.transform(X)
        logger.info("Clustering with KMeans...")
        pred_labels = KMeans(n_clusters=len(classes), random_state=42).fit_predict(
            cluster_embeddings
        )

        img_path_color = os.path.join(self.save_dir, "vis",
                                      f"umap_{self.model_name}_color.png")
        img_path_bw = os.path.join(self.save_dir, "vis",
                                   f"umap_{self.model_name}_bw.png")
        logger.info(f"Saving color UMAP to {img_path_color}")
        self.plot_umap_color(pred_labels, base_embeddings, classes, img_path_color)
        logger.info(f"Saving B/W UMAP to {img_path_bw}")
        self.plot_umap_bw(y, base_embeddings, classes, img_path_bw)
        logger.info("Evaluating clusters...")
        self.evaluate_clusters(X, y, pred_labels)
        logger.info("Pipeline finished successfully ✅")


if __name__ == "__main__":
    proj_dir = get_proj_dir()
    model_name = "inception_next_base"
    # model_name = "stripnet_small"
    # model_name = "medvit_large"
    # model_name = "mobileclip2_s4"
    # model_name = "resnet50"
    if model_name == "medvit_large":
        weights = fr"{proj_dir}//src//med_vit//MedViT_large_im1k.pth"
    elif model_name == "mobileclip2_s4":
        weights = fr"{proj_dir}//src//mobile_clip//weights//mobileclip2_s4.pt"
    elif model_name == "resnet50":
        weights = ""
    else:
        weights = fr"{proj_dir}//in//weights//{model_name}.pth"
    save_dir = fr"{proj_dir}//out//clusterisation"

    pipeline = ClusteringPipeline(model_name, weights, save_dir,
                                  h=384, w=384, batch_size=64)
    # TODO: provide a real torch Dataset and a list of class names
    training_set = RetinopathyDataset(mode="train",
                                      root_dir='/home/servml/Документы/datasets/eyepacs/eyepacs_augmented/augmented_resized_V2/')
    # classes = range(5)
    classes = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
    pipeline.run(training_set, classes)
