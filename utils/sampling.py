import numpy as np

def calculate_sampling_probabilities(labels, alpha=1.0, epsilon=1e-9):
    """
    计算基于类别频率的逆向采样概率。
    labels: 标签数组，每一列代表一个类别，每一行代表一个样本，值为0或1。
    alpha: 用于调整采样概率的幂指数。
    epsilon: 用于避免除以零，增加数值稳定性的小量。
    """

    # 计算类别频率
    class_frequencies = np.mean(labels, axis=0)

    # 计算逆频率采样概率
    sampling_probabilities = 1 / (class_frequencies + epsilon)

    # 归一化采样概率
    sampling_probabilities /= np.sum(sampling_probabilities)

    # 使用alpha调整尾部类别的重要性
    sampling_probabilities = np.power(sampling_probabilities, alpha)

    # 再次归一化以确保概率和为1
    sampling_probabilities /= np.sum(sampling_probabilities)

    return sampling_probabilities