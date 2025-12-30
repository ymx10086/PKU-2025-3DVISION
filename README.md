# ICP 精细配准程序运行说明

作者：杨明欣  
学号：2501112190  

---

## 一、运行环境

- **操作系统**：Windows
- **Python 版本**：Python 3.8 
- **依赖库**：
  - numpy  
  - scikit-learn  
  - matplotlib  

安装依赖：
```bash
pip install numpy scikit-learn matplotlib
```

## 二、程序运行

1. 将待配准的点云数据放入 `./3D_DATA` 目录下，支持的格式为：每个点云文件为空格分隔的文本文件，至少包含 3 列（x, y, z 坐标）。

2. 在命令行中运行以下命令：

```bash
python icp_merge.py --input_dir ./3D_DATA --output ./merge.asc --plot_dir ./icp_plots --plot
```

3. 运行完成后，合并后的点云数据将保存在 `./merge.asc` 文件中，ICP 收敛过程的可视化图将保存在 `./icp_plots` 目录下。
