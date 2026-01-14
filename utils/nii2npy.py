import os
import nibabel as nib
import numpy as np
from tqdm import tqdm  # 用于显示进度条

# 1. 设置路径
input_dir = 'dataset'  # 存放 1060 个文件的目录
output_dir = 'data_npy'       # 保存 .npy 文件的目录

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 2. 获取所有文件列表
files = [f for f in os.listdir(input_dir) if f.endswith('.ptseries.nii')]

print(f"找到 {len(files)} 个文件，开始转换...")

for filename in tqdm(files):
    # 构建完整路径
    file_path = os.path.join(input_dir, filename)
    
    try:
        # 使用 nibabel 加载 CIFTI 文件
        img = nib.load(file_path)
        
        # get_fdata() 会将数据提取为 numpy 数组
        # 对于 ptseries，通常形状是 (T, 360)，即 (时间步, 脑区数)
        data = img.get_fdata()
        
        # 如果你的神经网络要求脑区在第一维 (360, T)，可以进行转置：
        # data = data.T 
        
        # 生成输出文件名（替换后缀）
        out_name = filename.replace('.ptseries.nii', '.npy')
        save_path = os.path.join(output_dir, out_name)
        
        # 保存为 .npy 文件
        np.save(save_path, data.astype(np.float32)) # 建议强制转换成 float32 节省空间
        
    except Exception as e:
        print(f"处理文件 {filename} 时出错: {e}")

print("所有转换任务已完成！")