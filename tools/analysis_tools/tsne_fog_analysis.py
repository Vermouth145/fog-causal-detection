#!/usr/bin/env python3
"""
t-SNE visualization and centroid distance analysis for fog-shift experiment.

Jointly embeds baseline and CIM features into a shared t-SNE space for fair
comparison. Centroid distances are computed in the original feature space.

Usage:
python tools/analysis_tools/tsne_fog_analysis.py \
    --data-dir ./analysis_results \
    --out-dir ./analysis_results
"""

import argparse
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


# ===============================
# t-SNE configuration
# ===============================

TSNE_KWARGS = dict(
    n_components=2,
    perplexity=30,
    learning_rate=200,
    n_iter=3000,
    metric='cosine',
    random_state=0,
)


# ===============================
# Fog visualization setting
# Use string keys to avoid float precision issue
# ===============================

FOG_COLORS = {
    '0.005': '#2ca02c',   # light fog
    '0.010': '#1f77b4',   # medium fog
    '0.020': '#d62728',   # heavy fog
}


FOG_LEGEND = {
    '0.005': r'Light fog ($\beta$=0.005)',
    '0.010': r'Medium fog ($\beta$=0.010)',
    '0.020': r'Heavy fog ($\beta$=0.020)',
}


# ===============================
# Argument
# ===============================

def parse_args():

    parser = argparse.ArgumentParser(
        description='Joint t-SNE fog-shift analysis'
    )

    parser.add_argument(
        '--data-dir',
        type=str,
        default='./analysis_results'
    )

    parser.add_argument(
        '--out-dir',
        type=str,
        default='./analysis_results'
    )

    return parser.parse_args()



# ===============================
# Load data
# ===============================

def load_data(data_dir):

    baseline_X = np.load(
        os.path.join(data_dir, 'baseline_X.npy')
    )

    ours_Xu = np.load(
        os.path.join(data_dir, 'ours_Xu.npy')
    )

    fog_labels = np.load(
        os.path.join(data_dir, 'fog_labels.npy')
    )

    # fix floating precision
    fog_labels = np.round(
        fog_labels,
        3
    )

    class_labels = np.load(
        os.path.join(data_dir, 'class_labels.npy')
    )


    print(
        f'Baseline feature: {baseline_X.shape}'
    )

    print(
        f'Ours feature:     {ours_Xu.shape}'
    )

    print(
        f'Fog labels: {np.unique(fog_labels)}'
    )


    # consistency check

    assert baseline_X.shape[0] == ours_Xu.shape[0], \
        "Baseline and ours sample numbers mismatch"


    assert baseline_X.shape[0] == fog_labels.shape[0], \
        "Feature and fog label numbers mismatch"


    print(
        "Data consistency check passed."
    )


    return (
        baseline_X,
        ours_Xu,
        fog_labels,
        class_labels
    )



# ===============================
# Joint t-SNE
# ===============================

def joint_tsne_features(
        baseline_X,
        ours_Xu
):

    N = baseline_X.shape[0]


    X_all = np.concatenate(
        [
            baseline_X,
            ours_Xu
        ],
        axis=0
    )


    print(
        "Joint feature:",
        X_all.shape
    )


    # normalize

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_all
    )


    # PCA

    pca = PCA(
        n_components=50,
        svd_solver='randomized',
        random_state=0
    )


    X_pca = pca.fit_transform(
        X_scaled
    )


    print(
        "PCA explained variance:",
        f"{pca.explained_variance_ratio_.sum():.3f}"
    )


    # t-SNE

    tsne = TSNE(
        **TSNE_KWARGS
    )


    X_tsne = tsne.fit_transform(
        X_pca
    )


    baseline_tsne = X_tsne[:N]

    ours_tsne = X_tsne[N:]


    return (
        baseline_tsne,
        ours_tsne
    )



# ===============================
# Plot
# ===============================

def plot_tsne(
        X_tsne,
        fog_labels,
        save_path
):


    fig, ax = plt.subplots(
        figsize=(7,6)
    )


    fog_labels = np.round(
        fog_labels,
        3
    )


    unique_betas = sorted(
        np.unique(fog_labels)
    )


    for beta in unique_betas:


        beta_key = f"{float(beta):.3f}"


        mask = (
            fog_labels == beta
        )


        print(
            "Plot:",
            beta_key,
            "samples:",
            mask.sum(),
            "color:",
            FOG_COLORS.get(beta_key)
        )


        ax.scatter(

            X_tsne[mask,0],

            X_tsne[mask,1],

            color=FOG_COLORS.get(
                beta_key,
                'gray'
            ),

            label=FOG_LEGEND.get(
                beta_key,
                beta_key
            ),

            alpha=0.7,

            s=18,

            edgecolors='none'

        )


    ax.set_xlabel(
        't-SNE dim 1',
        fontsize=12
    )

    ax.set_ylabel(
        't-SNE dim 2',
        fontsize=12
    )


    ax.legend(
        fontsize=10,
        markerscale=1.5
    )


    ax.grid(
        True,
        alpha=0.3
    )


    fig.tight_layout()


    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )


    plt.close(fig)


    print(
        "Saved:",
        save_path
    )



# ===============================
# Centroid distance
# ===============================

def compute_centroid_distances(
        X,
        fog_labels
):


    fog_labels = np.round(
        fog_labels,
        3
    )


    betas = sorted(
        np.unique(fog_labels)
    )


    centroids = {}


    for beta in betas:

        mask = (
            fog_labels == beta
        )

        centroids[beta] = (
            X[mask].mean(axis=0)
        )


    distances = {}


    for i in range(len(betas)):

        for j in range(
            i+1,
            len(betas)
        ):

            b1 = betas[i]

            b2 = betas[j]


            d = np.linalg.norm(
                centroids[b1]
                -
                centroids[b2]
            )


            key = (
                f'{b1:.3f} vs {b2:.3f}'
            )


            distances[key] = d



    distances['mean'] = np.mean(
        list(distances.values())
    )


    return distances



# ===============================
# Main
# ===============================

def main():

    args = parse_args()


    os.makedirs(
        args.out_dir,
        exist_ok=True
    )


    (
        baseline_X,
        ours_Xu,
        fog_labels,
        _
    ) = load_data(
        args.data_dir
    )



    print(
        "Running joint t-SNE..."
    )


    (
        tsne_base,
        tsne_ours
    ) = joint_tsne_features(
        baseline_X,
        ours_Xu
    )


    plot_tsne(
        tsne_base,
        fog_labels,
        os.path.join(
            args.out_dir,
            'tsne_baseline.png'
        )
    )


    plot_tsne(
        tsne_ours,
        fog_labels,
        os.path.join(
            args.out_dir,
            'tsne_ours.png'
        )
    )



    print(
        "Computing centroid distances..."
    )


    dist_base = compute_centroid_distances(
        baseline_X,
        fog_labels
    )


    dist_ours = compute_centroid_distances(
        ours_Xu,
        fog_labels
    )



    report = os.path.join(
        args.out_dir,
        'feature_shift_distance.txt'
    )


    with open(report,'w') as f:


        f.write(
            "Feature Shift Distance Report\n"
        )

        f.write(
            "="*50+"\n\n"
        )


        f.write(
            "Baseline Faster R-CNN:\n"
        )


        for k,v in dist_base.items():

            f.write(
                f"{k}: {v:.4f}\n"
            )


        f.write(
            "\nOurs CIM:\n"
        )


        for k,v in dist_ours.items():

            f.write(
                f"{k}: {v:.4f}\n"
            )


        reduction = (
            dist_base['mean']
            -
            dist_ours['mean']
        )


        pct = (
            reduction
            /
            dist_base['mean']
            *
            100
        )


        f.write(
            "\nMean distance reduction:\n"
        )

        f.write(
            f"{pct:.2f}%\n"
        )


    print(
        "Saved:",
        report
    )


    print(
        "Done."
    )



if __name__ == '__main__':

    main()