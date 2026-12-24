from pathlib import Path

import torch
import random
import numpy as np
from opt import args
from sklearn import metrics
from scipy.optimize import linear_sum_assignment
from scipy.linalg import inv
from kmeans_gpu import kmeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score


def cluster_acc(y_true, y_pred):
    """
    calculate clustering acc and f1-score
    Args:
        y_true: the ground truth
        y_pred: the clustering id

    Returns: acc and f1-score
    """
    # Match cluster IDs one-to-one without changing any observation.
    labels, true_idx = np.unique(y_true, return_inverse=True)
    _, pred_idx = np.unique(y_pred, return_inverse=True)
    counts = np.zeros((len(labels), len(labels)), dtype=np.int64)
    np.add.at(counts, (true_idx, pred_idx), 1)
    rows, cols = linear_sum_assignment(-counts)
    mapping = np.empty(len(labels), dtype=int)
    mapping[cols] = rows
    matched = mapping[pred_idx]
    return (metrics.accuracy_score(true_idx, matched),
            metrics.f1_score(true_idx, matched, average="macro"))


def eva(y_true, y_pred, show_details=True):
    """
    evaluate the clustering performance
    Args:
        y_true: the ground truth
        y_pred: the predicted label
        show_details: if print the details
    Returns: None
    """
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method='arithmetic')
    ari = ari_score(y_true, y_pred)
    if show_details:
        print(':acc {:.4f}'.format(acc), ', nmi {:.4f}'.format(nmi), ', ari {:.4f}'.format(ari),
              ', f1 {:.4f}'.format(f1))
    return acc, nmi, ari, f1


def resolve_dataset_dir(dataset_name):
    """按数据集选择一个完整目录，避免混用不同来源的矩阵和标签。"""
    here = Path(__file__).resolve().parent
    roots = (
        here.parent / "CoCo-main" / "dataset",             # 小组仓库
        here / "dataset",                                # 独立运行
        here.parent / "CoCo-C" / "CoCo-main" / "dataset",  # 桌面原实验
    )
    missing = []
    for root in roots:
        directory = root / dataset_name
        files = [directory / f"{dataset_name}_{kind}.npy" for kind in ("adj", "feat", "label")]
        absent = [path.name for path in files if not path.is_file()]
        if not absent:
            return directory
        missing.append(f"{directory} 缺少 {', '.join(absent)}")
    raise FileNotFoundError(
        f"找不到完整的 {dataset_name} 数据集。请按 README 第 2 节补齐同一目录中的文件。\n"
        + "\n".join(missing)
    )


def load_graph_data(dataset_name, show_details=False):
    """
    load graph data
    :param dataset_name: the name of the dataset
    :param show_details: if show the details of dataset
    - dataset name
    - features' shape
    - labels' shape
    - adj shape
    - edge num
    - category num
    - category distribution
    :return: the features, labels and adj, cluster number
    """
    directory = resolve_dataset_dir(dataset_name)
    feat = np.load(directory / f"{dataset_name}_feat.npy")
    label = np.load(directory / f"{dataset_name}_label.npy")
    adj = np.load(directory / f"{dataset_name}_adj.npy", mmap_mode="r")
    cluster_num = len(np.unique(label))
    node_num = feat.shape[0]
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0]/2))
        print("category num:          ", max(label)-min(label)+1)
        print("category distribution: ")
        for i in range(max(label)+1):
            print("label", i, end=":")
            print(len(label[np.where(label == i)]))
        print("++++++++++++++++++++++++++++++")

    if args.n_input != -1:
        pca = PCA(n_components=args.n_input)
        feat = pca.fit_transform(feat)
    return feat, label, adj, node_num, cluster_num


def normalize_adj(adj, self_loop=True, symmetry=False):
    """
    normalize the adj matrix
    :param adj: input adj matrix
    :param self_loop: if add the self loop or not
    :param symmetry: symmetry normalize or not
    :return: the normalized adj matrix
    """
    # Row/column scaling avoids forming and inverting a dense diagonal matrix.
    a = np.array(adj, dtype=np.float64, copy=True, order="F")
    if self_loop:
        a.flat[::a.shape[0] + 1] += 1
    inv_d = 1.0 / a.sum(axis=0)
    if symmetry:
        scale = np.sqrt(inv_d)
        a *= scale[:, None]
        a *= scale[None, :]
    else:
        a *= inv_d[:, None]
    return a


def setup_seed(seed):
    """
    setup random seed to fix the result
    Args:
        seed: random seed
    Returns: None
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def phi(feature, true_labels, cluster_num):
    predict_labels, centers = kmeans(X=feature, num_clusters=cluster_num, distance="euclidean", device=feature.device)
    acc, nmi, ari, f1 = eva(true_labels, predict_labels.numpy(), show_details=False)
    return 100 * acc, 100 * nmi, 100 * ari, 100 * f1, predict_labels.numpy(), centers


def laplacian_filtering(A, X, t):
    # The original filter removes the diagonal, adds one self-loop, then
    # applies (I - L)^t X. Here I - L is the normalized adjacency.
    a = np.array(A, dtype=np.float32, copy=True)
    np.fill_diagonal(a, 0)
    norm = torch.from_numpy(normalize_adj(a, self_loop=True, symmetry=True))
    x = torch.as_tensor(X, dtype=norm.dtype)
    for _ in range(t):
        x = norm @ x
    return x.float()


def diffusion_adj(adj, mode="ppr", transport_rate=0.2):
    """CoCo PPR diffusion. Reuse storage for the large AMAP matrix."""
    if mode != "ppr":
        raise ValueError(mode)
    a = normalize_adj(adj, self_loop=True, symmetry=True)
    a *= -(1 - transport_rate)
    a.flat[::a.shape[0] + 1] += 1
    diffusion = inv(a, overwrite_a=True)
    diffusion *= transport_rate
    return diffusion
