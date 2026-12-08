"""Pool categories and visualize only fog labels, with matched object identities."""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
import sys
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

root = Path(sys.argv[1]).resolve()
out = root / 'fog_only'
out.mkdir(exist_ok=True)
manifest = json.loads((root / 'run_manifest.json').read_text())
betas = manifest['fog_betas']
categories = manifest['classes']
blocks = {beta: {'baseline': [], 'cim': [], 'identities': []} for beta in betas}
for category in categories:
    d = root / category
    metadata = json.loads((d / 'sample_metadata.json').read_text())
    baseline, cim = np.load(d / 'baseline_X.npy'), np.load(d / 'ours_Xu.npy')
    for i, record in enumerate(metadata):
        block = blocks[record['beta']]
        block['baseline'].append(baseline[i])
        block['cim'].append(cim[i])
        block['identities'].append([record['image_id'], record['gt_index'], category])

reference = blocks[betas[0]]['identities']
for beta in betas:
    assert blocks[beta]['identities'] == reference
assert len({(r[0], r[1]) for r in reference}) == len(reference)
selection = np.sort(np.random.RandomState(42).choice(len(reference), 500, replace=False))
selected = [reference[i] for i in selection]
metadata = dict(source_run=str(root), available_objects_per_fog=len(reference),
                sampled_objects_per_fog=500, sampling_seed=42,
                selection='Uniform random subset of the existing pooled category-capped RoI set; same identities in all fog levels',
                category_counts=dict(Counter(r[2] for r in selected)),
                identities=selected, separate_embeddings=True,
                preprocessing='StandardScaler then PCA(50), fitted separately for each detector',
                tsne=dict(perplexity=30, learning_rate=200, n_iter=3000,
                          metric='cosine', init='pca', random_state=0, n_jobs=1))
(out / 'sampling_and_method.json').write_text(json.dumps(metadata, indent=2))
labels = np.repeat(np.array(betas, dtype=np.float32), len(selection))
np.save(out / 'fog_labels.npy', labels)
colors = ['#2ca02c', '#1f77b4', '#d62728']
legend = [Line2D([0], [0], marker='o', linestyle='', color=color,
                 label='{} fog ($\\beta$={:.3f})'.format(name, beta))
          for color, name, beta in zip(colors, ['Light', 'Medium', 'Heavy'], betas)]


def draw(ax, embedding, title):
    # Interleave fog levels so the final color drawn does not cover the others systematically.
    order = np.random.RandomState(42).permutation(len(labels))
    color_array = np.repeat(np.array(colors), len(selection))
    ax.scatter(embedding[order, 0], embedding[order, 1], c=color_array[order],
               s=10, alpha=.55, edgecolors='none')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('t-SNE dim 1'); ax.set_ylabel('t-SNE dim 2')
    ax.grid(alpha=.15)
    ax.legend(handles=legend, fontsize=8, loc='best')


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
stats = {}
for key, title, ax in zip(['baseline', 'cim'], ['Faster R-CNN', 'CIM'], axes):
    x = np.concatenate([np.stack(blocks[beta][key])[selection] for beta in betas])
    np.save(out / (key + '_features.npy'), x)
    pca = PCA(n_components=50, svd_solver='randomized', random_state=0)
    xp = pca.fit_transform(StandardScaler().fit_transform(x))
    print('START_TSNE', key, x.shape, 'PCA variance', pca.explained_variance_ratio_.sum(), flush=True)
    embedding = TSNE(n_components=2, **metadata['tsne']).fit_transform(xp)
    assert embedding.shape == (1500, 2) and np.isfinite(embedding).all()
    np.save(out / ('tsne_' + key + '.npy'), embedding)
    stats[key] = dict(pca_explained_variance=float(pca.explained_variance_ratio_.sum()))
    draw(ax, embedding, title)
    single, single_ax = plt.subplots(figsize=(6, 5))
    draw(single_ax, embedding, title + ' - all categories pooled')
    single.tight_layout()
    single.savefig(out / ('tsne_' + key + '.png'), dpi=250)
    single.savefig(out / ('tsne_' + key + '.pdf'))
    plt.close(single)
    print('COMPLETE', key, flush=True)
fig.suptitle('All categories pooled - colored only by fog density', fontsize=14)
fig.tight_layout()
fig.savefig(out / 'TSNE_fog_only.png', dpi=250)
fig.savefig(out / 'TSNE_fog_only.pdf')
plt.close(fig)
(out / 'embedding_stats.json').write_text(json.dumps(stats, indent=2))
(out / '说明.md').write_text('\n'.join([
    '# 仅按雾浓度着色的 t-SNE', '',
    '将已正确加载 checkpoint 的八类 RoI 特征合并，不再按类别分图，颜色仅表示雾浓度。',
    '从原先每类最多500个的特征池（每雾级{}个目标）中，固定种子42随机抽取500个目标，三雾级使用相同目标身份，共1500条特征/模型。'.format(len(reference)),
    '这不是对原始验证集全部目标的无偏抽样，因为来源特征池已应用每类500个上限。类别组成见 sampling_and_method.json。',
    'Baseline和CIM分别做StandardScaler、PCA50维和t-SNE，参数相同；横纵坐标分别自动缩放。',
    '两个独立嵌入的绝对位置、簇面积和轴数值不可用于跨模型定量比较。',
    '点的绘制顺序随机交错，避免重雾颜色总在最后覆盖其他雾级。',
    '混合类别并不会消除特征中的类别或实例信息，因此不保证按雾级分群。图中不显示类别标签。',
    'TSNE_fog_only.png/pdf为并排总图；tsne_baseline和tsne_cim为单图；npy保存特征、雾级和二维坐标。',
    ''
]), encoding='utf-8')
print('ALL_COMPLETE', out, flush=True)
