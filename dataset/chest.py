import json
import  os
from glob import glob
from itertools import chain

import numpy as np
from PIL import Image
import pandas as pd
from jittor.dataset import Dataset


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from itertools import combinations
from PIL import Image
import os
from glob import glob


class chexpert(Dataset):
    """
    Reference: https://github.com/Optimization-AI/ICCV2021_DeepAUC
    """
    gray_images = True
    task = 'multilabel'  # choose from 'binary', 'multiclass' or 'multilabel'
    num_labels = 5  # choose None for binary and multiclass

    def __init__(self,
                 root='',
                 mode='train',
                 transform=None,
                 class_index=-1,
                 use_frontal=False,
                 use_upsampling=False,
                 flip_label=False,
                 verbose=True,
                 upsampling_cols=['Cardiomegaly', 'Consolidation'],
                 train_cols=['Cardiomegaly', 'Edema', 'Consolidation', 'Atelectasis', 'Pleural Effusion'],
                #  train_cols=['No Finding',
                #              'Enlarged Cardiomediastinum', 
                #              'Cardiomegaly', 
                #              'Lung Opacity',
                #              'Lung Lesion',	
                #              'Edema', 
                #              'Consolidation', 
                #              'Pneumonia', 
                #              'Atelectasis', 
                #              'Pneumothorax', 
                #              'Pleural Effusion', 
                #              'Pleural Other',	
                #              'Fracture',	
                #              'Support Devices'],
                 **kwargs,
                 ):

        # change test to valid b.c. no test split is reserved.
        if mode == 'test':
            mode = 'valid'

        # load data from csv
        self.classes = train_cols
        self.df = pd.read_csv(os.path.join(root, f'{mode}.csv'))
        self.df['Path'] = self.df['Path'].str.replace('CheXpert-v1.0-small/', '', regex=False)
        self.df['Path'] = self.df['Path'].str.replace('CheXpert-v1.0/', '', regex=False)
        if use_frontal:
            self.df = self.df[self.df['Frontal/Lateral'] == 'Frontal']

        # upsample selected cols
        if use_upsampling:
            assert isinstance(upsampling_cols, list), 'Input should be list!'
            sampled_df_list = []
            for col in upsampling_cols:
                print('Upsampling %s...' % col)
                sampled_df_list.append(self.df[self.df[col] == 1])
            self.df = pd.concat([self.df] + sampled_df_list, axis=0)

        # impute missing values
        for col in train_cols:
            if col in ['Edema', 'Atelectasis']:
                # self.df[col].replace(-1, 1, inplace=True)
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in ['Cardiomegaly', 'Consolidation', 'Pleural Effusion']:
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            elif col in ['No Finding', 'Enlarged Cardiomediastinum', 'Lung Opacity', 'Lung Lesion', 'Pneumonia',
                         'Pneumothorax', 'Pleural Other', 'Fracture', 'Support Devices']:  # other labels
                self.df[col].replace(-1, 0, inplace=True)
                self.df[col].fillna(0, inplace=True)
            else:
                self.df[col].fillna(0, inplace=True)

        self._num_images = len(self.df)

        # 0 --> -1
        if flip_label and class_index != -1:  # In multi-class mode we disable this option!
            self.df.replace(0, -1, inplace=True)

        # assert class_index in [-1, 0, 1, 2, 3, 4], 'Out of selection!'
        assert root != '', 'You need to pass the correct location for the dataset!'

        if class_index == -1:  # 5 classes
            if verbose:
                print('Multi-label mode: True, Number of classes: [%d]' % len(train_cols))
                print('-' * 30)
            self.select_cols = train_cols
            self.value_counts_dict = {}
            for class_key, select_col in enumerate(train_cols):
                class_value_counts_dict = self.df[select_col].value_counts().to_dict()
                self.value_counts_dict[class_key] = class_value_counts_dict
        else:
            self.select_cols = [train_cols[class_index]]  # this var determines the number of classes
            self.value_counts_dict = self.df[self.select_cols[0]].value_counts().to_dict()

        self.class_index = class_index
        self.transform = transform

        self._images_list = [root + path for path in self.df['Path'].tolist()]
        if class_index != -1:
            self.targets = self.df[train_cols].values[:, class_index].tolist()
        else:
            self.targets = self.df[train_cols].values.tolist()

        if verbose:
            if class_index != -1:
                if flip_label:
                    self.imratio = self.value_counts_dict[1] / (self.value_counts_dict[-1] + self.value_counts_dict[1])
                    if verbose:
                        print('-' * 30)
                        print('Found %s images in total, %s positive images, %s negative images' % (
                        self._num_images, self.value_counts_dict[1], self.value_counts_dict[-1]))
                        print('%s(C%s): imbalance ratio is %.4f' % (self.select_cols[0], class_index, self.imratio))
                        print('-' * 30)
                else:
                    self.imratio = self.value_counts_dict[1] / (self.value_counts_dict[0] + self.value_counts_dict[1])
                    if verbose:
                        print('-' * 30)
                        print('Found %s images in total, %s positive images, %s negative images' % (
                        self._num_images, self.value_counts_dict[1], self.value_counts_dict[0]))
                        print('%s(C%s): imbalance ratio is %.4f' % (self.select_cols[0], class_index, self.imratio))
                        print('-' * 30)
            else:
                imratio_list = []
                for class_key, select_col in enumerate(train_cols):
                    try:
                        imratio = self.value_counts_dict[class_key][1] / (
                                    self.value_counts_dict[class_key][0] + self.value_counts_dict[class_key][1])
                    except:
                        if len(self.value_counts_dict[class_key]) == 1:
                            only_key = list(self.value_counts_dict[class_key].keys())[0]
                            if only_key == 0:
                                self.value_counts_dict[class_key][1] = 0
                                imratio = 0  # no postive samples
                            else:
                                self.value_counts_dict[class_key][1] = 0
                                imratio = 1  # no negative samples

                    imratio_list.append(imratio)
                    if verbose:
                        # print ('-'*30)
                        print('Found %s images in total, %s positive images, %s negative images' % (
                        self._num_images, self.value_counts_dict[class_key][1], self.value_counts_dict[class_key][0]))
                        print('%s(C%s): imbalance ratio is %.4f' % (select_col, class_key, imratio))
                        print()
                        # print ('-'*30)
                self.imratio = np.mean(imratio_list)
                self.imratio_list = imratio_list

        pos_ratio = np.array(self.targets).mean(axis=0)
        self.weight = np.stack([pos_ratio, 1 - pos_ratio], axis=1)
        self.norm_weight = None

    @property
    def class_counts(self):
        return self.value_counts_dict

    @property
    def imbalance_ratio(self):
        return self.imratio

    @property
    def num_classes(self):
        return len(self.select_cols)

    @property
    def data_size(self):
        return self._num_images

    def __len__(self):
        return self._num_images

    def __getitem__(self, idx):
        image = Image.open(self._images_list[idx])

        if self.transform:
            image = self.transform(image)

        if self.class_index != -1:  # multi-class mode
            label = np.array(self.targets[idx]).reshape(-1).astype(np.float32)
        else:
            label = np.array(self.targets[idx]).reshape(-1).astype(np.float32)

        return image, label

    def count_labels(self):
        self.x = self._images_list
        self.y = self.targets
        label_counts = np.sum(self.y, axis=0)

        sorted_indices = np.argsort(label_counts)[::-1]
        sorted_labels = np.array(self.classes)[sorted_indices]
        sorted_counts = label_counts[sorted_indices]

        # Plot the vertical bar chart
        plt.figure(figsize=(16, 12))
        plt.bar(sorted_labels, sorted_counts)
        plt.xlabel('Labels')
        plt.ylabel('Counts')
        plt.title('Long-Tail Distribution of Chexpert')
        plt.xticks(rotation=45)  # Rotate the x-axis labels for better readability
        plt.tight_layout()  # Adjust layout to avoid overlapping text
        plt.savefig("/home/hj/Papers/TMI2024/figuers/figures_chexpert/long-tail-chexpert.pdf")

    def compute_cooccurrence(self):
        """统计类别共现的数量"""
        self.x = self._images_list
        self.y = self.targets
        cooccurrence_dict = defaultdict(lambda: [0, []])  # 存储计数和样本对
        
        for idx in range(len(self)):
            labels = self.y[idx]
            sample_id = self.x[idx]

            # 查找标签中共同出现的类别对
            for (i, j) in combinations(np.where(np.array(labels) == 1)[0], 2):
                cooccurrence_dict[(i, j)][0] += 1
                cooccurrence_dict[(i, j)][1].append(sample_id)
        
        return cooccurrence_dict

    def visualize_cooccurrence(self, cooccurrence_dict):
        """可视化类别共现矩阵"""
        self.x = self._images_list
        self.y = self.targets
        cooccurrence_matrix = np.zeros((self.num_labels, self.num_labels))

        for (i, j), (count, _) in cooccurrence_dict.items():
            cooccurrence_matrix[i, j] = count
            cooccurrence_matrix[j, i] = count
        
        plt.figure(figsize=(10, 8))
        plt.imshow(cooccurrence_matrix, cmap='hot', interpolation='nearest')
        plt.colorbar(label='Co-occurrence Count')
        plt.title('Co-occurrence Heatmap of Categories')
        plt.xlabel('Category')
        plt.ylabel('Category')
        plt.xticks(range(self.num_labels), labels=self.classes, rotation=90)
        plt.yticks(range(self.num_labels), labels=self.classes)
        plt.tight_layout()
        # plt.show()
        plt.savefig("/home/hj/Papers/TMI2024/figuers/figures_chexpert/co-occ.pdf")

    def visualize_cooccurrence_bar(self, cooccurrence_dict):
        """将类别共现计算结果显示为柱状图"""
        self.x = self._images_list
        self.y = self.targets

        cooccurrence_counts = []
        category_pairs = []

        # 将共现对的计数提取到列表中
        for (i, j), (count, _) in cooccurrence_dict.items():
            cooccurrence_counts.append(count)
            category_pairs.append((i, j))

        # 按共现次数从大到小排序
        sorted_counts, sorted_pairs = zip(*sorted(zip(cooccurrence_counts, category_pairs), reverse=True))

        # 绘制柱状图
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(sorted_counts)), sorted_counts, color='blue')
        plt.xlabel('Co-occurring Category Pairs')
        plt.ylabel('Co-occurrence Count')
        plt.title('Category Co-occurrence Counts (Sorted Bar Chart)')
        plt.xticks(range(len(sorted_counts)), [f'({self.classes[i]}, {self.classes[j]})' for (i, j) in sorted_pairs], rotation=90)
        plt.tight_layout()
        plt.savefig("/home/hj/Papers/TMI2024/figuers/figures_chexpert/co-occ-bar.pdf")

    def compute_co_occurrence_matrix(self):
        """
        计算标签的共现矩阵。
        返回的矩阵是标签对的共现概率矩阵。
        """
        # 获取类别数量和标签
        num_labels = len(self.classes)  # 类别数量
        co_occurrence_matrix = np.zeros((num_labels, num_labels), dtype=np.float32)  # 初始化共现矩阵

        # 遍历所有样本的标签
        for label in self.y:
            # 找到当前样本中为正的类别索引
            pos_labels = np.where(label == 1)[0]
            # 计算这些类别的两两共现
            for i in range(len(pos_labels)):
                for j in range(i + 1, len(pos_labels)):
                    co_occurrence_matrix[pos_labels[i], pos_labels[j]] += 1
                    co_occurrence_matrix[pos_labels[j], pos_labels[i]] += 1

        # 将共现次数归一化为概率
        num_samples = len(self.y)  # 样本总数
        co_occurrence_matrix /= num_samples

        return co_occurrence_matrix

    def normalize_co_occurrence_matrix(self, co_occurrence_matrix):
        """
        对共现矩阵的每一行进行归一化
        """
        self.x = self._images_list
        self.y = self.targets

        row_sums = co_occurrence_matrix.sum(axis=1, keepdims=True)  # 计算每行的和
        normalized_matrix = co_occurrence_matrix / row_sums  # 每行除以该行的和
        # total_sum = np.sum(co_occurrence_matrix)
        # normalized_matrix = co_occurrence_matrix / total_sum

        return normalized_matrix

    def plot_co_occurrence_heatmap(self, co_occurrence_matrix):
        """
        绘制标签共现矩阵的热力图。
        """
        self.x = self._images_list
        self.y = self.targets

        # co_occurrence_matrix = self.normalize_co_occurrence_matrix(co_occurrence_matrix)
        plt.figure(figsize=(10, 8))
        import seaborn as sns
        sns.heatmap(co_occurrence_matrix, annot=True, fmt='.2f', cmap='Blues', xticklabels=self.classes, 
                    yticklabels=self.classes, cbar=True)
        plt.title("Label Co-occurrence Matrix Heatmap")
        # plt.xlabel("Labels")
        # plt.ylabel("Labels")
        plt.xticks(rotation=45)
        plt.yticks(rotation=45)
        plt.tight_layout()
        plt.savefig("/home/hj/Papers/TMI2024/figuers/figures_chexpert/co-matrix.pdf")
        print("DONE!")
        # plt.show()



class nihchest(Dataset):
    gray_images = True
    task = 'multilabel'  # choose from 'binary', 'multiclass' or 'multilabel'
    num_labels = 14      # choose None for binary and multiclass
    # num_labels = 15
    
    def __init__(self, args, root='', mode='train', transform=None):
        super().__init__()
        self.root = root
        self.transform = transform

        # 1. load csv & set path
        df = pd.read_csv(os.path.join(self.root, 'Data_Entry_2017.csv'))
        img_paths = {os.path.basename(x): x for x in glob(os.path.join(self.root, 'images', '*.png'))}
        df['path'] = df['Image Index'].map(img_paths.get)

        # 2. set train flag
        split_flag = {}
        with open(os.path.join(self.root, 'train_list_mm.txt'), 'rt') as f:
            split_flag.update({x.strip('\n'): 'train' for x in f.readlines()})

        with open(os.path.join(self.root, 'valid_list_mm.txt'), 'rt') as f:
            split_flag.update({x.strip('\n'): 'valid' for x in f.readlines()})

        with open(os.path.join(self.root, 'test_list_mm.txt'), 'rt') as f:
            split_flag.update({x.strip('\n'): 'test' for x in f.readlines()})

        df['split'] = df['Image Index'].map(split_flag.get)

        # 3. change label to one-hot label
        df['Finding Labels'] = df['Finding Labels'].map(lambda x: x.replace('No Finding', ''))
        # df['Finding Labels'] = df['Finding Labels'].map(lambda x: x if x != 'No Finding' else 'No Finding')
        
        all_labels = np.unique(list(chain(*df['Finding Labels'].map(lambda x: x.split('|')).tolist())))
        all_labels = [x for x in all_labels if len(x) > 0]

        for c_label in all_labels:
            if len(c_label) > 1:  # leave out empty labels
                df[c_label] = df['Finding Labels'].map(lambda finding: 1.0 if c_label in finding else 0.)

        # 4. split dataset into train, test
        df_split = df[df['split'] == mode]
        self.x = df_split['path'].values.tolist()
        self.y = df_split[all_labels].values
        self.classes = all_labels
        self.norm_weight = np.array(self.y).sum(axis=0) / (np.array(self.y).sum(axis=0) ** 2).sum() ** 0.5
        # self.weight = (1 / np.array(self.y).mean(axis=0)) / (1 / np.array(self.y).sum(axis=0)).mean()
        self.weight = np.stack([1 / (np.array(self.y) == 0).astype(float).sum(axis=0),1 / (np.array(self.y) == 1).astype(float).sum(axis=0)], axis=1)

        self.set_attrs(
            batch_size=args.batch_size,
            shuffle= True if mode == 'train' else False,
        )


    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        # image = Image.open(self.x[idx])
        image = Image.open(self.x[idx]).convert('RGB')
        label = np.asarray(self.y[idx]).astype(np.float32)

        if self.transform:
            image = self.transform(image)
            
        image = np.array(image).astype(np.float32)

        return image, label
    
    def label_counts_list(self):
        label_counts = np.sum(self.y, axis=0)

        return label_counts


def load_json(file_path):
    with open(file_path, 'rt') as f:
        return json.load(f)


class mimic:
    gray_images = True
    task = 'multilabel'  # choose from 'binary', 'multiclass' or 'multilabel'
    num_labels = 14  # choose None for binary and multiclass
    def __init__(self, root, mode='train', transform=None):
        self.root = root
        self.img_root = os.path.join(root, 'img_512')
        self.transform = transform
        self.classes = ["Atelectasis", "Cardiomegaly", "Consolidation",	"Edema", "Enlarged Cardiomediastinum",
                        "Fracture", "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other",
                        "Pneumonia", "Pneumothorax", "Support Devices"]
        self.weight = None
        self.norm_weight = None

        if mode == 'train':
            self.x = load_json(os.path.join(root, 'train_x.json'))
            self.y = load_json(os.path.join(root, 'train_y.json'))
        else:
            self.x = load_json(os.path.join(root, 'test_x.json'))
            self.y = load_json(os.path.join(root, 'test_y.json'))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        image = Image.open(os.path.join(self.img_root, self.x[item]))
        label = np.asarray(self.y[item]).astype(np.float32)

        if self.transform:
            image = self.transform(image)

        return image, label


class all:
    gray_images = True
    task = 'multilabel'  # choose from 'binary', 'multiclass' or 'multilabel'
    num_labels = 21  # choose None for binary and multiclass
    def __init__(self, root, mode='train', transform=None):
        self.root = root
        self.img_root = root
        self.transform = transform
        self.classes = [
            'Lung Opacity', 'Atelectasis', 'Cardiomegaly', 'Consolidation',
            'Edema', 'Pleural Effusion', 'Emphysema', 'Enlarged Cardiomediastinum',
            'Fibrosis', 'Fracture', 'Hernia', 'Infiltration',
            'Lung Lesion', 'Mas', 'Nodule', 'No Finding',
            'Pleural Thickening', 'Pleural Other', 'Pneumonia', 'Pneumothorax',
            'Support Devices'
        ]
        self.weight = None
        self.norm_weight = None

        if mode == 'train':
            self.x = load_json(os.path.join(root, 'train_x.json'))
            self.y = load_json(os.path.join(root, 'train_y.json'))
        else:
            self.x = load_json(os.path.join(root, 'test_x.json'))
            self.y = load_json(os.path.join(root, 'test_y.json'))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, item):
        image = Image.open(os.path.join(self.root, self.x[item]))
        label = np.asarray(self.y[item]).astype(np.float32)

        if self.transform:
            image = self.transform(image)

        return image, label

