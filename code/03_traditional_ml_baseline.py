import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, accuracy_score
from skimage import io, color
from skimage.transform import resize
from skimage.util import img_as_float
from skimage.feature import hog, SIFT
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import joblib  # 用于高效保存/加载模型、特征等对象

# -------------------------- 1. 路径配置（统一管理结果与缓存） --------------------------
# 项目根目录（自动定位，避免相对路径歧义）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 数据、结果、缓存路径
DATA_ROOT = os.path.join(BASE_DIR, "data", "PlantDoc")
TRAIN_DIR = os.path.join(DATA_ROOT, "TRAIN")
TEST_DIR = os.path.join(DATA_ROOT, "TEST")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "traditional_ml")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")  # 专门存储“一次生成永久调用”的文件
# 创建目录（确保路径存在）
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# 缓存文件路径映射（清晰管理，便于调用）
CACHE_FILES = {
    "class_info": os.path.join(RESULTS_DIR, "class_info.json"),  # 类别映射
    "train_data": os.path.join(CACHE_DIR, "train_data.npz"),  # 训练集（图像+标签）
    "test_data": os.path.join(CACHE_DIR, "test_data.npz"),  # 测试集（图像+标签）
    "hog": os.path.join(CACHE_DIR, "hog_features.npz"),  # HOG特征（训练+测试）
    "sift": os.path.join(CACHE_DIR, "sift_features.pkl"),  # SIFT特征（所有+分集）
    "kmeans_bow": os.path.join(CACHE_DIR, "kmeans_bow.pkl"),  # BoW词典模型
    "bow": os.path.join(CACHE_DIR, "bow_features.npz"),  # BoW特征（训练+测试）
    "scalers": os.path.join(CACHE_DIR, "feature_scalers.pkl"),  # 特征标准化器
    "trained_models": os.path.join(CACHE_DIR, "trained_models.pkl")  # 训练好的模型
}
# 结果文件路径
RESULT_FILES = {
    "all_results": os.path.join(RESULTS_DIR, "all_results.json"),  # 所有模型评估结果
    "acc_table": os.path.join(RESULTS_DIR, "accuracy_table.csv")  # 准确率汇总表
}


# -------------------------- 2. 类别信息加载（一次生成，永久调用） --------------------------
def load_class_info():
    """优先加载缓存的类别信息，无缓存则生成并保存（键确保为整数）"""
    if os.path.exists(CACHE_FILES["class_info"]):
        print(f"[类别信息] 加载缓存文件：{CACHE_FILES['class_info']}")
        with open(CACHE_FILES["class_info"], "r", encoding="utf-8") as f:
            class_info = json.load(f)
        # 修复可能的字符串键问题，强制转为整数键
        class_info["idx_to_chinese"] = {int(k): v for k, v in class_info["idx_to_chinese"].items()}
        return (
            class_info["class_names"],
            class_info["class_to_idx"],
            class_info["idx_to_chinese"],
            len(class_info["class_names"])
        )

    # 无缓存：从训练集生成类别信息
    print(f"[类别信息] 未找到缓存，从{TRAIN_DIR}提取...")
    dataset = ImageFolder(TRAIN_DIR)
    class_names = dataset.classes
    class_to_idx = dataset.class_to_idx
    num_classes = len(class_names)
    # 强制生成整数键的映射（避免后续KeyError）
    idx_to_chinese = {idx: name for idx, name in enumerate(class_names)}

    # 保存到文件（一次生成，后续直接调用）
    save_info = {
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "idx_to_chinese": idx_to_chinese
    }
    with open(CACHE_FILES["class_info"], "w", encoding="utf-8") as f:
        json.dump(save_info, f, ensure_ascii=False, indent=2)
    print(f"[类别信息] 已保存到：{CACHE_FILES['class_info']}")
    return class_names, class_to_idx, idx_to_chinese, num_classes


# -------------------------- 3. 数据加载（一次加载生成文件，后续直接调用） --------------------------
def load_data_with_permanent_cache(data_type, target_size=(224, 224)):
    """
    数据加载：仅第一次从文件夹加载，生成.npz文件；后续直接读取该文件，无重复加载步骤
    data_type: "train" 或 "test"，指定加载训练集/测试集
    """
    # 确定数据目录和缓存文件
    if data_type == "train":
        data_dir = TRAIN_DIR
        cache_path = CACHE_FILES["train_data"]
    elif data_type == "test":
        data_dir = TEST_DIR
        cache_path = CACHE_FILES["test_data"]
    else:
        raise ValueError("data_type必须为'train'或'test'")

    # 优先读取缓存文件（无加载文件夹步骤）
    if os.path.exists(cache_path):
        print(f"[{data_type}数据] 直接调用缓存文件：{cache_path}")
        data = np.load(cache_path, allow_pickle=True)  # 支持存储图像列表
        return data["images"], data["labels"]

    # 第一次加载：从文件夹读取并生成缓存文件
    print(f"[{data_type}数据] 未找到缓存，从{data_dir}加载...")
    dataset = ImageFolder(data_dir)
    images = []
    labels = []
    corrupted_imgs = []  # 记录损坏图像

    for img_path, label in tqdm(dataset.imgs, desc=f"加载{data_type}集图像"):
        try:
            # 图像预处理（统一格式）
            img = io.imread(img_path)
            img = img_as_float(img)  # 转为[0,1]浮点数
            # 处理单通道/多通道异常
            if len(img.shape) == 2:
                img = np.expand_dims(img, axis=-1)
            elif len(img.shape) != 3:
                corrupted_imgs.append(img_path)
                continue
            # 处理4通道图像（转为3通道）
            if img.shape[-1] == 4:
                img = img[..., :3]
            elif img.shape[-1] not in (1, 3):
                corrupted_imgs.append(img_path)
                continue
            # 统一尺寸+转为灰度图
            img = resize(img, target_size + (img.shape[-1],), anti_aliasing=True)
            img = color.rgb2gray(img) if img.shape[-1] == 3 else img.squeeze(-1)
            # 确保尺寸正确
            if img.shape != target_size:
                corrupted_imgs.append(img_path)
                continue

            images.append(img)
            labels.append(label)
        except Exception as e:
            print(f"处理图像{img_path}失败：{str(e)}")
            corrupted_imgs.append(img_path)

    # 保存损坏图像记录（即时保存结果）
    if corrupted_imgs:
        corr_path = os.path.join(RESULTS_DIR, f"corrupted_{data_type}_imgs.txt")
        with open(corr_path, "w") as f:
            f.write("\n".join(corrupted_imgs))
        print(f"[{data_type}数据] {len(corrupted_imgs)}张损坏图像已记录到：{corr_path}")

    # 生成缓存文件（一次生成，后续直接调用）
    np.savez_compressed(cache_path, images=images, labels=np.array(labels))
    print(f"[{data_type}数据] 已生成永久缓存：{cache_path}（后续无需重新加载文件夹）")
    return images, np.array(labels)


# -------------------------- 4. 特征提取（HOG/SIFT-BoW，每步即时保存） --------------------------
def extract_hog_features(images_train, images_test):
    """提取HOG特征，即时保存到缓存，后续直接调用"""
    # 优先加载缓存
    if os.path.exists(CACHE_FILES["hog"]):
        print("[HOG特征] 加载缓存文件：{CACHE_FILES['hog']}")
        hog_data = np.load(CACHE_FILES["hog"])
        return hog_data["train"], hog_data["test"]

    # 提取训练集HOG
    print("[HOG特征] 未找到缓存，开始提取训练集特征...")
    hog_train = []
    for img in tqdm(images_train, desc="提取训练集HOG"):
        feat = hog(
            img,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            orientations=9,
            block_norm="L2-Hys",
            feature_vector=True,
            channel_axis=None  # 单通道图像指定
        )
        hog_train.append(feat)
    hog_train = np.array(hog_train)

    # 提取测试集HOG
    print("[HOG特征] 提取测试集特征...")
    hog_test = []
    for img in tqdm(images_test, desc="提取测试集HOG"):
        feat = hog(
            img,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            orientations=9,
            block_norm="L2-Hys",
            feature_vector=True,
            channel_axis=None
        )
        hog_test.append(feat)
    hog_test = np.array(hog_test)

    # 即时保存结果
    np.savez_compressed(CACHE_FILES["hog"], train=hog_train, test=hog_test)
    print(f"[HOG特征] 已保存到缓存：{CACHE_FILES['hog']}（特征维度：{hog_train.shape[1]}）")
    return hog_train, hog_test


def extract_sift_bow_features(images_train, images_test, num_clusters=128):
    """提取SIFT特征+生成BoW特征"""
    # 步骤1：加载/提取SIFT特征（用joblib保存列表，而非np.savez）
    if os.path.exists(CACHE_FILES["sift"]):
        print(f"[SIFT特征] 加载缓存文件：{CACHE_FILES['sift']}")
        sift_data = joblib.load(CACHE_FILES["sift"])  # joblib支持保存不均匀列表
        all_sift = sift_data["all_sift"]
        sift_train = sift_data["sift_train"]
        sift_test = sift_data["sift_test"]
    else:
        print(f"[SIFT特征] 未找到缓存，开始提取...")
        sift_detector = SIFT()
        sift_train = []  # 存储：每个元素是(特征点数量, 128)的数组（允许长度不同）
        sift_test = []
        all_sift = []  # 存储所有图像的SIFT特征（用于KMeans训练，需合并为均匀数组）

        # 提取训练集SIFT
        for img in tqdm(images_train, desc="提取训练集SIFT"):
            sift_detector.detect_and_extract(img)
            # 处理无特征点的情况（用0填充1个特征点，避免后续报错）
            if sift_detector.descriptors is None or len(sift_detector.descriptors) == 0:
                desc = np.zeros((1, 128), dtype=np.float64)
            else:
                desc = sift_detector.descriptors.astype(np.float64)  # 统一数据类型
            sift_train.append(desc)
            all_sift.append(desc)

        # 提取测试集SIFT
        for img in tqdm(images_test, desc="提取测试集SIFT"):
            sift_detector.detect_and_extract(img)
            if sift_detector.descriptors is None or len(sift_detector.descriptors) == 0:
                desc = np.zeros((1, 128), dtype=np.float64)
            else:
                desc = sift_detector.descriptors.astype(np.float64)
            sift_test.append(desc)
            all_sift.append(desc)

        # 合并all_sift为均匀数组（用于KMeans训练，仅这一步需要统一形状）
        all_sift = np.vstack(all_sift)  # 此时all_sift是(总特征点数量, 128)的均匀数组

        # 用joblib保存（支持保存list类型，避免np.savez的不均匀错误）
        joblib.dump(
            {"all_sift": all_sift, "sift_train": sift_train, "sift_test": sift_test},
            CACHE_FILES["sift"]
        )
        print(f"[SIFT特征] 已保存到缓存：{CACHE_FILES['sift']}")

    # 步骤2：加载/训练KMeans（BoW词典）（原逻辑不变）
    if os.path.exists(CACHE_FILES["kmeans_bow"]):
        print(f"[KMeans模型] 加载缓存文件：{CACHE_FILES['kmeans_bow']}")
        kmeans = joblib.load(CACHE_FILES["kmeans_bow"])
    else:
        print(f"[KMeans模型] 未找到缓存，训练{num_clusters}类词典...")
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        kmeans.fit(all_sift)
        joblib.dump(kmeans, CACHE_FILES["kmeans_bow"])
        print(f"[KMeans模型] 已保存到缓存：{CACHE_FILES['kmeans_bow']}")

    # 步骤3：加载/生成BoW特征（原逻辑不变，BoW特征是均匀的128维数组）
    if os.path.exists(CACHE_FILES["bow"]):
        print(f"[BoW特征] 加载缓存文件：{CACHE_FILES['bow']}")
        bow_data = np.load(CACHE_FILES["bow"])
        return bow_data["train"], bow_data["test"]
    else:
        print(f"[BoW特征] 未找到缓存，开始生成...")
        bow_train = []
        bow_test = []

        # 生成训练集BoW（每个图像对应1个128维数组，形状均匀）
        for desc in tqdm(sift_train, desc="生成训练集BoW"):
            cluster_labels = kmeans.predict(desc)
            bow, _ = np.histogram(cluster_labels, bins=range(num_clusters + 1), density=True)
            bow_train.append(bow)

        # 生成测试集BoW
        for desc in tqdm(sift_test, desc="生成测试集BoW"):
            cluster_labels = kmeans.predict(desc)
            bow, _ = np.histogram(cluster_labels, bins=range(num_clusters + 1), density=True)
            bow_test.append(bow)

        # BoW特征是均匀数组，可正常用np.savez保存
        bow_train = np.array(bow_train, dtype=np.float64)
        bow_test = np.array(bow_test, dtype=np.float64)
        np.savez_compressed(CACHE_FILES["bow"], train=bow_train, test=bow_test)
        print(f"[BoW特征] 已保存到缓存：{CACHE_FILES['bow']}（特征维度：{bow_train.shape[1]}）")
        return bow_train, bow_test


# -------------------------- 5. 特征标准化（即时保存标准化器，后续直接调用） --------------------------
def standardize_features(train_feat, test_feat, feat_type):
    """特征标准化（HOG/BoW），保存标准化器，后续直接加载使用"""
    # 加载已保存的标准化器
    if os.path.exists(CACHE_FILES["scalers"]):
        scalers = joblib.load(CACHE_FILES["scalers"])
        if feat_type in scalers:
            print(f"[{feat_type}标准化] 加载缓存的标准化器")
            scaler = scalers[feat_type]
            return scaler.transform(train_feat), scaler.transform(test_feat)
        else:
            scalers = scalers  # 新增当前特征的标准化器
    else:
        scalers = {}  # 初始化标准化器字典

    # 训练标准化器
    print(f"[{feat_type}标准化] 未找到缓存，训练标准化器...")
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_feat)
    test_scaled = scaler.transform(test_feat)

    # 即时保存标准化器（多特征共享一个文件）
    scalers[feat_type] = scaler
    joblib.dump(scalers, CACHE_FILES["scalers"])
    print(f"[{feat_type}标准化] 已保存标准化器到：{CACHE_FILES['scalers']}")
    return train_scaled, test_scaled


# -------------------------- 6. 模型训练与评估（实时绘图+即时保存） --------------------------
def plot_confusion_matrix(cm, feat_type, model_name, idx_to_chinese):
    """混淆矩阵绘制：单模型训练完立即调用，绘制后直接保存，不等待其他步骤"""
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]  # 兼容中文+英文标签
    plt.rcParams["axes.unicode_minus"] = False
    num_classes = cm.shape[0]
    # 获取中文类别标签（确保与索引匹配）
    chinese_labels = [idx_to_chinese[idx] for idx in range(num_classes)]

    # 绘制混淆矩阵
    fig, ax = plt.subplots(figsize=(14, 12))  # 适配27类别的图大小
    im = ax.imshow(cm, cmap=plt.cm.Blues, aspect="auto")  # 自动调整宽高比
    # 添加颜色条
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("样本数量", rotation=-90, va="bottom")

    # 设置坐标轴与标题
    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=chinese_labels,
        yticklabels=chinese_labels,
        xlabel="预测类别",
        ylabel="真实类别",
        title=f"{model_name}（特征：{feat_type}）混淆矩阵\n准确率：{np.trace(cm) / np.sum(cm):.2%}"
    )
    # 旋转x轴标签避免重叠
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # 在矩阵单元格中添加数值（小数值不显示，避免拥挤）
    thresh = cm.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            if cm[i, j] > 0:  # 只显示非零值
                ax.text(
                    j, i, int(cm[i, j]),  # 转为整数显示
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=5  # 适配27类别的字体大小
                )

    # 紧凑布局+保存（即时保存，不等待）
    plt.tight_layout()
    cm_save_path = os.path.join(RESULTS_DIR, f"cm_{model_name}_{feat_type}.png")
    plt.savefig(cm_save_path, dpi=300, bbox_inches="tight")  # 避免标签被截断
    plt.close()  # 关闭图像释放内存
    print(f"📊 混淆矩阵已保存到：{cm_save_path}")


def train_and_evaluate_single_model(model, train_feat, train_label, test_feat, test_label, feat_type, model_name,
                                    idx_to_chinese):
    """
    单模型训练+评估：训练完立即绘图+保存模型+记录结果
    核心：不等待所有模型，训练一个、处理一个、保存一个
    """
    print(f"\n=== 开始训练：{model_name}（特征：{feat_type}）===")
    # 训练模型（捕获可能的异常，避免单模型报错中断整体流程）
    try:
        model.fit(train_feat, train_label)
    except Exception as e:
        print(f"❌ {model_name}（{feat_type}）训练失败：{str(e)}")
        return None  # 返回None，后续不记录该模型

    # 模型评估
    test_pred = model.predict(test_feat)
    acc = accuracy_score(test_label, test_pred)
    cm = confusion_matrix(test_label, test_pred)
    print(f"✅ {model_name}（{feat_type}）测试集准确率：{acc:.4f}")

    # 1. 即时保存训练好的模型（单模型独立文件，避免覆盖）
    model_save_path = os.path.join(CACHE_DIR, f"model_{model_name}_{feat_type}.pkl")
    joblib.dump(model, model_save_path)
    print(f"📦 模型已保存到：{model_save_path}")

    # 2. 即时绘制并保存混淆矩阵（训练完立即执行，不等待其他模型）
    plot_confusion_matrix(cm, feat_type, model_name, idx_to_chinese)

    # 3. 整理当前模型结果（用于后续汇总）
    return {
        "model": model_name,
        "feature": feat_type,
        "accuracy": round(acc, 4),
        "confusion_matrix": cm.tolist(),  # 转为列表，便于JSON保存
        "save_time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")  # 记录训练时间
    }


def batch_train_evaluate(models, features, train_labels, test_labels, idx_to_chinese):
    """
    批量训练所有模型-特征组合：
    每训练完一个模型，立即保存模型+绘图+记录结果，实时更新结果文件
    """
    # 加载已有的结果（避免重复训练时覆盖历史结果）
    all_results = []
    if os.path.exists(RESULT_FILES["all_results"]):
        print(f"[结果记录] 加载历史结果：{RESULT_FILES['all_results']}")
        with open(RESULT_FILES["all_results"], "r", encoding="utf-8") as f:
            all_results = json.load(f)

    # 遍历所有特征-模型组合（训练一个、处理一个）
    for train_feat, test_feat, feat_type in features:
        for model, model_name in models:
            # 跳过已训练过的组合（避免重复劳动）
            is_trained = any(
                res["model"] == model_name and res["feature"] == feat_type
                for res in all_results
            )
            if is_trained:
                print(f"\n⚠️ {model_name}（{feat_type}）已训练过，跳过...")
                continue

            # 训练当前模型并获取结果
            current_result = train_and_evaluate_single_model(
                model, train_feat, train_labels, test_feat, test_labels,
                feat_type, model_name, idx_to_chinese
            )
            # 若训练成功，添加到结果列表并即时保存
            if current_result is not None:
                all_results.append(current_result)
                # 实时更新结果文件（避免程序中断丢失结果）
                with open(RESULT_FILES["all_results"], "w", encoding="utf-8") as f:
                    json.dump(all_results, f, ensure_ascii=False, indent=2)
                print(f"📝 结果已更新到：{RESULT_FILES['all_results']}")

    return all_results


# -------------------------- 7. 结果汇总（实时生成表格，无需等待所有步骤） --------------------------
def summarize_results(all_results):
    """结果汇总：生成准确率CSV表格，训练完一个模型就可更新，无需等待全部"""
    import pandas as pd

    # 转换结果为DataFrame（过滤训练失败的记录）
    valid_results = [res for res in all_results if res is not None]
    if not valid_results:
        print("[结果汇总] 无有效训练结果，跳过表格生成...")
        return

    df = pd.DataFrame(valid_results)
    # 生成准确率透视表（行：模型，列：特征，值：准确率）
    acc_table = df.pivot_table(
        index="model",
        columns="feature",
        values="accuracy",
        aggfunc="first"  # 若有重复，取第一个结果
    ) * 100  # 转为百分比
    acc_table.columns = [f"{col} 准确率(%)" for col in acc_table.columns]
    acc_table = acc_table.round(2)  # 保留2位小数

    # 即时保存CSV表格（每次训练完都会更新）
    acc_table.to_csv(RESULT_FILES["acc_table"], encoding="utf-8-sig")
    print(f"\n📊 准确率汇总表已保存到：{RESULT_FILES['acc_table']}")
    print("\n=== 当前准确率汇总（%）===")
    print(acc_table)

    # 计算并打印最优结果（可选，增强结果可读性）
    max_acc = df["accuracy"].max()
    best_res = df[df["accuracy"] == max_acc].iloc[0]
    print(f"\n🏆 当前最优结果：")
    print(f"   模型：{best_res['model']}")
    print(f"   特征：{best_res['feature']}")
    print(f"   准确率：{best_res['accuracy']:.2%}")


# -------------------------- 8. 主函数（流程控制：按步骤执行，支持断点续跑） --------------------------
def main():
    print("=" * 50)
    print("开始执行传统机器学习基线模型（支持断点续跑+实时保存）")
    print("=" * 50)

    # 步骤1：加载类别信息（一次生成，后续直接调用）
    class_names, class_to_idx, idx_to_chinese, num_classes = load_class_info()
    print(f"[初始化] 类别数量：{num_classes}，类别列表：{class_names[:5]}...")  # 显示前5个类别

    # 步骤2：加载数据（一次加载生成文件，后续直接调用缓存）
    train_imgs, train_labels = load_data_with_permanent_cache("train")
    test_imgs, test_labels = load_data_with_permanent_cache("test")
    print(f"[数据加载完成] 训练集：{len(train_imgs)}张，测试集：{len(test_imgs)}张")

    # 步骤3：提取特征（HOG + SIFT-BoW，每步即时保存缓存）
    # 3.1 提取HOG特征
    hog_train, hog_test = extract_hog_features(train_imgs, test_imgs)
    # 3.2 提取SIFT-BoW特征
    bow_train, bow_test = extract_sift_bow_features(train_imgs, test_imgs, num_clusters=128)
    print(f"[特征提取完成] HOG维度：{hog_train.shape[1]}，BoW维度：{bow_train.shape[1]}")

    # 步骤4：特征标准化（即时保存标准化器，后续直接调用）
    # 4.1 HOG特征标准化
    hog_train_scaled, hog_test_scaled = standardize_features(hog_train, hog_test, "HOG")
    # 4.2 BoW特征标准化
    bow_train_scaled, bow_test_scaled = standardize_features(bow_train, bow_test, "SIFT-BoW")
    print(f"[特征标准化完成] 所有特征已标准化")

    # 步骤5：定义模型与特征组合（可灵活调整）
    # 模型列表（支持新增/删除模型）
    models = [
        (SVC(kernel="linear", C=1.0, random_state=42, probability=True), "SVM_Linear"),
        (SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42, probability=True), "SVM_RBF"),
        (LogisticRegression(C=1.0, max_iter=500, random_state=42, multi_class="ovr", solver="saga"),
         "Logistic_Regression"),
        (MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", max_iter=1000, random_state=42), "MLP")
    ]
    # 特征列表（与标准化后的特征对应）
    features = [
        (hog_train_scaled, hog_test_scaled, "HOG"),
        (bow_train_scaled, bow_test_scaled, "SIFT-BoW")
    ]
    print(f"[模型-特征配置] 模型数量：{len(models)}，特征类型：{[f[2] for f in features]}")

    # 步骤6：批量训练与评估（实时保存+即时绘图）
    all_results = batch_train_evaluate(models, features, train_labels, test_labels, idx_to_chinese)

    # 步骤7：结果汇总（生成表格+显示最优结果）
    summarize_results(all_results)

    print("\n" + "=" * 50)
    print("所有任务执行完成！所有结果已保存至：")
    print(f"  - 模型缓存：{CACHE_DIR}")
    print(f"  - 评估结果：{RESULTS_DIR}")
    print("=" * 50)


# -------------------------- 9. 入口调用（确保主函数只在直接运行时执行） --------------------------
if __name__ == "__main__":
    # 导入pandas（仅在主函数执行时导入，避免前期加载耗时）
    import pandas as pd

    # 捕获全局异常，避免程序意外中断时无提示
    try:
        main()
    except Exception as e:
        print(f"\n❌ 程序执行异常：{str(e)}")