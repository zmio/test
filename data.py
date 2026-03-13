import os
import numpy as np
import torch

import scipy.io

def load_and_normalize_mat_folder(folder_path):
    data_list = []
    for filename in os.listdir(folder_path):
        if filename.endswith('.mat'):
            file_path = os.path.join(folder_path, filename)
            mat_data = scipy.io.loadmat(file_path)
            # 假设数据在'matrix'键下，根据实际情况修改
            key = [k for k in mat_data.keys() if not k.startswith('__')][0]
            arr = mat_data[key].astype(np.float32)
            # 归一化到[0,1]
            arr_min = arr.min()
            arr_max = arr.max()
            norm_arr = (arr - arr_min) / (arr_max - arr_min + 1e-8)
            tensor = torch.from_numpy(norm_arr)
            data_list.append(tensor)
    return data_list

# 用法示例
folder = 'your_mat_folder_path.mat'
tensors = load_and_normalize_mat_folder(folder)