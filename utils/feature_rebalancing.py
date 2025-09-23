import numpy as np
from tqdm import tqdm


def generate_gaussian_models(X , y) : 
    """
    X : 是一个第一阶段生成的特征图 是 ：size x n_classes x D
    y : 是训练集合的label ： size x 14
    
    根据这个来生成我的高斯模型：就是X中的每一个类别都生成一个1 和 0的高斯模型这样我们就生成了2 * n_classes
    的高斯模型，就是统计每个类的 1 的样本数量的特征算均值方差对应的0的样本数量的特征算均值样本方差这样。
    """
    batch_size, n_classes, feature_size = X.shape

    gaussian_models = {}

    for class_idx in range(n_classes):
        # 获取当前类别的特征和标签
        class_features = X[:, class_idx, :]
        class_labels = y[:, class_idx]

        # 对标签为1的样本计算均值和方差
        features_1 = class_features[class_labels == 1]
        # mean_1 = features_1.mean(dim=0) if len(features_1) > 0 else torch.zeros(feature_size)
        # std_1 = features_1.std(dim=0) if len(features_1) > 0 else torch.ones(feature_size)
        mean_1 = np.mean(features_1,axis=0)
        normed_1 = features_1 - mean_1
        covariance_1 = np.matmul(normed_1.T,normed_1) / (len(features_1) - 1)



        # 对标签为0的样本计算均值和方差
        features_0 = class_features[class_labels == 0]
        # mean_0 = features_0.mean(dim=0) if len(features_0) > 0 else torch.zeros(feature_size)
        # std_0 = features_0.std(dim=0) if len(features_0) > 0 else torch.ones(feature_size)
        mean_0 = np.mean(features_0,axis=0)
        normed_0 = features_0 - mean_0
        covariance_0 = np.matmul(normed_0.T,normed_0) / (len(features_0) - 1)


        gaussian_models[class_idx] = {
            "1": {"mean": mean_1, "covariance": covariance_1},
            "0": {"mean": mean_0, "covariance": covariance_0}
        }

    return gaussian_models

def sample_classes(sampling_probabilities):
    """
    根据每个类别的采样概率决定是否采样该类别。
    sampling_probabilities: 每个类别的采样概率数组。
    返回一个数组，包含每个类别是否被采样的决定（采样为True，不采样为False）。
    """
    sampled_classes = np.random.rand(len(sampling_probabilities)) < sampling_probabilities
    
    return sampled_classes.astype(int)





def virtual_representations_multilabel(gaussian_models , probs , size = 1000):
    """
    生成1000个虚拟的特征如下：
    每次都根据probs和def sample_classes(sampling_probabilities):这个函数确定每次生成的样本的标签是那些
    然后生成的标签中如果是0的话就去该类的0的高斯分布中生成虚拟的特征如果是1就是该类1的高斯分布中生成虚拟特征最后生成的样本特征
    就是这些特征的combine，然后标签就是sample_classes这个函数sample出来的标签
    """
    n_classes = len(probs)
    virtual_features = []
    virtual_labels = []

    for _ in tqdm(range(size) , desc = "Generating virtual representations"):
        labels = sample_classes(probs)
        sample_features = np.zeros((n_classes, gaussian_models[0]['0']['mean'].shape[0]))

        for class_id in range(n_classes) : 
            label = labels[class_id]
            mean = gaussian_models[class_id][str(int(label))]['mean']
            cov = gaussian_models[class_id][str(int(label))]['covariance']
            # cov = make_positive_semidefinite(cov)
            # try:
            #     sample_features[class_id] = np.random.multivariate_normal(mean, cov)
            # except np.linalg.LinAlgError:
            #     # 如果协方差矩阵不正定，则采样均值向量作为特征
            #     sample_features[class_id] = mean

            sample_features[class_id] = np.random.multivariate_normal(mean, cov)

        # virtual_features.append(sample_features.flatten())
        virtual_features.append(sample_features)

        virtual_labels.append(labels)

    
    return np.array(virtual_features), np.array(virtual_labels)