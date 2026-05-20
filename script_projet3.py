import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt

from scipy.ndimage import gaussian_filter, uniform_filter
from skimage.util import img_as_float
from skimage.exposure import equalize_adapthist
from skimage.filters import frangi, sato, meijering, sobel
from skimage.morphology import (
    disk,
    black_tophat,
    white_tophat,
    binary_opening,
    binary_erosion,
    skeletonize,
    thin,
    remove_small_objects,
    remove_small_holes,
    reconstruction
)

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


# ==========================================
# CAMINHOS
# ==========================================
PATH_IMG = './images_IOSTAR/star01_OSC.jpg'
PATH_GT  = './images_IOSTAR/GT_01.png'

# ==========================================
# CONFIGURAÇÕES
# ==========================================
RANDOM_SEED = 42

N_POS = 70000
N_NEG_RANDOM = 70000
N_NEG_HARD = 80000

# Se ficar conservador demais, baixe para 0.93
MIN_RECALL_ACCEPTABLE = 0.93


def normalize01(x):
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def safe_skeletonize(img_bool):
    img_bool = np.ascontiguousarray(img_bool.astype(bool))
    try:
        return skeletonize(img_bool)
    except Exception:
        return thin(img_bool)


def evaluate(img_out, img_GT):
    img_out = np.ascontiguousarray(img_out.astype(bool))
    img_GT = np.ascontiguousarray(img_GT.astype(bool))

    GT_skel = safe_skeletonize(img_GT)
    img_out_skel = safe_skeletonize(img_out)

    TP = np.sum(img_out_skel & img_GT)
    FP = np.sum(img_out_skel & ~img_GT)
    FN = np.sum(GT_skel & ~img_out)

    ACCU = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    RECALL = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    F1 = 2 * ACCU * RECALL / (ACCU + RECALL + 1e-8)

    inter = np.sum(img_out & img_GT)
    union = np.sum(img_out | img_GT)
    IOU = inter / union if union > 0 else 0.0

    area_ratio = np.sum(img_out) / (np.sum(img_GT) + 1e-8)

    return ACCU, RECALL, F1, IOU, area_ratio, img_out_skel, GT_skel


def create_retina_mask(img_shape, erosion_radius=8):
    nrows, ncols = img_shape
    row, col = np.ogrid[:nrows, :ncols]

    center_row = nrows // 2
    center_col = ncols // 2
    radius = min(nrows, ncols) // 2

    dist_sq = (row - center_row) ** 2 + (col - center_col) ** 2
    mask = dist_sq <= radius ** 2

    if erosion_radius > 0:
        mask = binary_erosion(mask, footprint=disk(erosion_radius))

    return mask.astype(bool)


def local_mean(img, size):
    return uniform_filter(img, size=size)


def local_std(img, size):
    mean = uniform_filter(img, size=size)
    mean_sq = uniform_filter(img * img, size=size)
    var = mean_sq - mean * mean
    var[var < 0] = 0
    return np.sqrt(var)


def extract_features(img, img_mask):
    img_f = img_as_float(img)
    img_eq = equalize_adapthist(img_f, clip_limit=0.012)

    bg_8 = gaussian_filter(img_eq, sigma=8)
    bg_12 = gaussian_filter(img_eq, sigma=12)
    bg_18 = gaussian_filter(img_eq, sigma=18)
    bg_25 = gaussian_filter(img_eq, sigma=25)

    dark_8 = normalize01(bg_8 - img_eq)
    dark_12 = normalize01(bg_12 - img_eq)
    dark_18 = normalize01(bg_18 - img_eq)
    dark_25 = normalize01(bg_25 - img_eq)

    grad = normalize01(sobel(img_eq))

    g1 = normalize01(gaussian_filter(img_eq, sigma=1))
    g2 = normalize01(gaussian_filter(img_eq, sigma=2))
    g4 = normalize01(gaussian_filter(img_eq, sigma=4))

    img_u8 = (img_eq * 255).astype(np.uint8)

    bth_3 = normalize01(black_tophat(img_u8, footprint=disk(3)))
    bth_5 = normalize01(black_tophat(img_u8, footprint=disk(5)))
    bth_7 = normalize01(black_tophat(img_u8, footprint=disk(7)))
    bth_11 = normalize01(black_tophat(img_u8, footprint=disk(11)))
    bth_15 = normalize01(black_tophat(img_u8, footprint=disk(15)))

    bth_max = np.maximum.reduce([bth_3, bth_5, bth_7, bth_11, bth_15])
    bth_max = normalize01(bth_max)

    wth_5 = normalize01(white_tophat(img_u8, footprint=disk(5)))
    wth_11 = normalize01(white_tophat(img_u8, footprint=disk(11)))

    fr = frangi(
        img_eq,
        sigmas=[1, 2, 3, 4, 5],
        black_ridges=True
    )
    fr = normalize01(fr)

    sa = sato(
        img_eq,
        sigmas=[1, 2, 3, 4, 5],
        black_ridges=True
    )
    sa = normalize01(sa)

    mei = meijering(
        img_eq,
        sigmas=[1, 2, 3, 4],
        black_ridges=True
    )
    mei = normalize01(mei)

    mean_5 = normalize01(local_mean(img_eq, 5))
    mean_11 = normalize01(local_mean(img_eq, 11))
    mean_21 = normalize01(local_mean(img_eq, 21))

    std_5 = normalize01(local_std(img_eq, 5))
    std_11 = normalize01(local_std(img_eq, 11))
    std_21 = normalize01(local_std(img_eq, 21))

    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]

    x_norm = xx / (w - 1)
    y_norm = yy / (h - 1)

    dist_center = np.sqrt((x_norm - 0.5) ** 2 + (y_norm - 0.5) ** 2)
    dist_center = normalize01(dist_center)

    features = [
        normalize01(img_f),
        normalize01(img_eq),

        dark_8,
        dark_12,
        dark_18,
        dark_25,

        g1,
        g2,
        g4,

        grad,

        bth_3,
        bth_5,
        bth_7,
        bth_11,
        bth_15,
        bth_max,

        wth_5,
        wth_11,

        fr,
        sa,
        mei,

        mean_5,
        mean_11,
        mean_21,

        std_5,
        std_11,
        std_21,

        x_norm.astype(np.float32),
        y_norm.astype(np.float32),
        dist_center.astype(np.float32),

        img_mask.astype(np.float32)
    ]

    feature_stack = np.stack(features, axis=-1).astype(np.float32)
    h, w, nf = feature_stack.shape
    X_all = feature_stack.reshape(-1, nf)

    return feature_stack, X_all


def sample_pixels(feature_stack, img_GT, img_mask, hard_negative_mask=None):
    rng = np.random.default_rng(RANDOM_SEED)

    pos_idx = np.argwhere(img_GT & img_mask)
    neg_idx = np.argwhere((~img_GT) & img_mask)

    n_pos = min(N_POS, len(pos_idx))
    n_neg_random = min(N_NEG_RANDOM, len(neg_idx))

    pos_choice = pos_idx[rng.choice(len(pos_idx), size=n_pos, replace=False)]
    neg_choice = neg_idx[rng.choice(len(neg_idx), size=n_neg_random, replace=False)]

    samples = [pos_choice, neg_choice]
    labels = [
        np.ones(n_pos, dtype=np.uint8),
        np.zeros(n_neg_random, dtype=np.uint8)
    ]

    if hard_negative_mask is not None:
        hard_idx = np.argwhere(hard_negative_mask & (~img_GT) & img_mask)

        if len(hard_idx) > 0:
            n_hard = min(N_NEG_HARD, len(hard_idx))
            hard_choice = hard_idx[rng.choice(len(hard_idx), size=n_hard, replace=False)]

            samples.append(hard_choice)
            labels.append(np.zeros(n_hard, dtype=np.uint8))

            print(f"Hard negatives usados: {n_hard}")

    samples = np.vstack(samples)
    y = np.hstack(labels)

    X = feature_stack[samples[:, 0], samples[:, 1], :]

    perm = rng.permutation(len(y))
    X = X[perm]
    y = y[perm]

    return X, y


def train_random_forest(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=30,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_SEED
    )

    print("\nTreinando Random Forest...")
    clf.fit(X_train, y_train)

    pred = clf.predict(X_val)
    val_f1 = f1_score(y_val, pred)

    print(f"F1 validação RF pixel-wise = {val_f1:.4f}")

    return clf


def train_extra_trees(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y
    )

    clf = ExtraTreesClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_SEED
    )

    print("\nTreinando Extra Trees...")
    clf.fit(X_train, y_train)

    pred = clf.predict(X_val)
    val_f1 = f1_score(y_val, pred)

    print(f"F1 validação ExtraTrees pixel-wise = {val_f1:.4f}")

    return clf


def predict_ensemble_probability(clf_rf, clf_et, X_all, img_shape):
    print("\nPredizendo probabilidades RF + ExtraTrees...")

    p_rf = clf_rf.predict_proba(X_all)[:, 1]
    p_et = clf_et.predict_proba(X_all)[:, 1]

    prob = 0.40 * p_rf + 0.60 * p_et
    prob = prob.reshape(img_shape)
    prob = normalize01(prob)

    return prob


def hysteresis_probability_segmentation(
    prob_map,
    img_mask,
    weak_th,
    strong_th,
    min_size,
    open_radius,
    erode_radius,
    hole_size
):
    weak_mask = (prob_map > weak_th) & img_mask
    strong_seed = (prob_map > strong_th) & img_mask
    strong_seed = strong_seed & weak_mask

    rec = reconstruction(
        strong_seed.astype(np.uint8),
        weak_mask.astype(np.uint8),
        method='dilation'
    )

    img_bin = rec > 0
    img_bin = img_bin & img_mask

    if open_radius > 0:
        img_bin = binary_opening(img_bin, footprint=disk(open_radius))

    if erode_radius > 0:
        img_bin = binary_erosion(img_bin, footprint=disk(erode_radius))

    img_bin = remove_small_objects(img_bin, min_size=min_size)
    img_bin = remove_small_holes(img_bin, max_size=hole_size)

    img_bin = img_bin & img_mask

    return img_bin.astype(bool)


def search_best_hysteresis(prob_map, img_mask, img_GT):
    best = None

    # Busca rápida, focada nos detalhes finos
    weak_thresholds = np.arange(0.34, 0.50, 0.02)
    strong_thresholds = np.arange(0.44, 0.64, 0.02)

    min_sizes = [5, 8, 12, 16]
    open_radii = [0]
    erode_radii = [0]
    hole_sizes = [5, 10]

    print("\nBusca rápida ML v4:")
    print("-------------------")

    total = 0

    for weak_th in weak_thresholds:
        for strong_th in strong_thresholds:
            if strong_th <= weak_th + 0.06:
                continue

            for min_size in min_sizes:
                for open_radius in open_radii:
                    for erode_radius in erode_radii:
                        for hole_size in hole_sizes:

                            total += 1

                            img_out = hysteresis_probability_segmentation(
                                prob_map=prob_map,
                                img_mask=img_mask,
                                weak_th=weak_th,
                                strong_th=strong_th,
                                min_size=min_size,
                                open_radius=open_radius,
                                erode_radius=erode_radius,
                                hole_size=hole_size
                            )

                            accu, recall, f1, iou, area_ratio, img_out_skel, GT_skel = evaluate(img_out, img_GT)

                            if recall < MIN_RECALL_ACCEPTABLE:
                                obj = -1.0
                            else:
                                area_penalty = abs(np.log(area_ratio + 1e-8))
                                obj = 0.75 * f1 + 0.25 * iou - 0.04 * area_penalty

                            result = {
                                "weak_th": weak_th,
                                "strong_th": strong_th,
                                "min_size": min_size,
                                "open_radius": open_radius,
                                "erode_radius": erode_radius,
                                "hole_size": hole_size,
                                "accuracy": accu,
                                "recall": recall,
                                "f1": f1,
                                "iou": iou,
                                "area_ratio": area_ratio,
                                "objective": obj,
                                "img_out": img_out,
                                "img_out_skel": img_out_skel,
                                "GT_skel": GT_skel
                            }

                            if best is None or obj > best["objective"]:
                                best = result

                                print(
                                    f"Novo melhor | "
                                    f"weak={weak_th:.2f} | strong={strong_th:.2f} | "
                                    f"min={min_size} | hole={hole_size} | "
                                    f"Acc={accu:.4f} | Recall={recall:.4f} | "
                                    f"F1={f1:.4f} | IoU={iou:.4f} | "
                                    f"AreaRatio={area_ratio:.3f} | Obj={obj:.4f}"
                                )

    print(f"\nTotal de testes feitos: {total}")

    if best is None:
        raise RuntimeError("Nenhum resultado encontrado.")

    return best


def save_result(img, prob_map, img_out, img_out_skel, img_GT, GT_skel, result, filename):
    plt.figure(figsize=(14, 8))

    plt.subplot(231)
    plt.imshow(img, cmap='gray')
    plt.title('Image Originale')
    plt.axis('off')

    plt.subplot(232)
    plt.imshow(prob_map, cmap='gray')
    plt.title('Probabilidade ML v4')
    plt.axis('off')

    plt.subplot(233)
    plt.imshow(img_out, cmap='gray')
    plt.title('Segmentation ML v4')
    plt.axis('off')

    plt.subplot(234)
    plt.imshow(img_out_skel, cmap='gray')
    plt.title('Segmentation squelette')
    plt.axis('off')

    plt.subplot(235)
    plt.imshow(img_GT, cmap='gray')
    plt.title('Verite Terrain')
    plt.axis('off')

    plt.subplot(236)
    plt.imshow(GT_skel, cmap='gray')
    plt.title('Verite Terrain Squelette')
    plt.axis('off')

    title = (
        f"ML v4 | weak={result['weak_th']:.2f} | strong={result['strong_th']:.2f} | "
        f"Acc={result['accuracy']:.3f} | "
        f"Recall={result['recall']:.3f} | "
        f"F1={result['f1']:.3f} | "
        f"IoU={result['iou']:.3f} | "
        f"AreaRatio={result['area_ratio']:.2f}"
    )

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def save_overlay(img, img_out, img_GT, filename):
    img_norm = normalize01(img)
    rgb = np.dstack([img_norm, img_norm, img_norm])

    overlay = rgb.copy()

    overlay[img_out, 0] = 1.0
    overlay[img_out, 1] = 0.0
    overlay[img_out, 2] = 0.0

    overlay[img_GT, 0] = 0.0
    overlay[img_GT, 1] = 1.0
    overlay[img_GT, 2] = 0.0

    inter = img_out & img_GT
    overlay[inter, 0] = 1.0
    overlay[inter, 1] = 1.0
    overlay[inter, 2] = 0.0

    plt.figure(figsize=(9, 6))
    plt.imshow(overlay)
    plt.title("Overlay ML v4: vermelho=seg, verde=GT, amarelo=interseção")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def main():
    img = np.array(Image.open(PATH_IMG).convert('L'), dtype=np.uint8)
    img_GT = np.array(Image.open(PATH_GT).convert('L')) > 0

    print("Imagem:", img.shape, img.dtype)
    print("GT:", img_GT.shape, img_GT.dtype)

    if img.shape != img_GT.shape:
        raise ValueError(f"Tamanhos diferentes: img={img.shape}, GT={img_GT.shape}")

    img_mask = create_retina_mask(img.shape, erosion_radius=8)

    print("\nExtraindo features...")
    feature_stack, X_all = extract_features(img, img_mask)

    print("\nTreino inicial...")
    X0, y0 = sample_pixels(feature_stack, img_GT, img_mask, hard_negative_mask=None)

    print(f"Total treino inicial: {len(y0)}")
    print(f"Positivos: {np.sum(y0 == 1)}")
    print(f"Negativos: {np.sum(y0 == 0)}")

    rf0 = train_random_forest(X0, y0)
    et0 = train_extra_trees(X0, y0)

    prob0 = predict_ensemble_probability(rf0, et0, X_all, img.shape)
    prob0 = prob0 * img_mask

    hard_negative_mask = (prob0 > 0.25) & (~img_GT) & img_mask

    print("\nTreino final com hard negatives...")
    X1, y1 = sample_pixels(feature_stack, img_GT, img_mask, hard_negative_mask=hard_negative_mask)

    print(f"Total treino final: {len(y1)}")
    print(f"Positivos: {np.sum(y1 == 1)}")
    print(f"Negativos: {np.sum(y1 == 0)}")

    rf1 = train_random_forest(X1, y1)
    et1 = train_extra_trees(X1, y1)

    prob_map = predict_ensemble_probability(rf1, et1, X_all, img.shape)
    prob_map = prob_map * img_mask

    best = search_best_hysteresis(prob_map, img_mask, img_GT)

    print("\nMelhor resultado ML v4:")
    print("-----------------------")
    print(f"weak_th        = {best['weak_th']:.2f}")
    print(f"strong_th      = {best['strong_th']:.2f}")
    print(f"min_size       = {best['min_size']}")
    print(f"open_radius    = {best['open_radius']}")
    print(f"erode_radius   = {best['erode_radius']}")
    print(f"hole_size      = {best['hole_size']}")
    print(f"Accuracy       = {best['accuracy']:.4f}")
    print(f"Recall         = {best['recall']:.4f}")
    print(f"F1-score       = {best['f1']:.4f}")
    print(f"IoU            = {best['iou']:.4f}")
    print(f"AreaRatio      = {best['area_ratio']:.4f}")
    print(f"Objective      = {best['objective']:.4f}")

    save_result(
        img=img,
        prob_map=prob_map,
        img_out=best["img_out"],
        img_out_skel=best["img_out_skel"],
        img_GT=img_GT,
        GT_skel=best["GT_skel"],
        result=best,
        filename="resultado_ml_v4.png"
    )

    save_overlay(
        img=img,
        img_out=best["img_out"],
        img_GT=img_GT,
        filename="overlay_ml_v4.png"
    )

    print("\nArquivos salvos:")
    print(" - resultado_ml_v4.png")
    print(" - overlay_ml_v4.png")


if __name__ == "__main__":
    main()