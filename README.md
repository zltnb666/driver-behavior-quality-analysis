# Driver Behavior Quality Analysis

驾驶行为数据集质量分析工具，用于评估驾驶特征的稳定性与区分度。

## 模块说明

| 文件                  | 功能                                            |
| --------------------- | ----------------------------------------------- |
| `data_loader.py`      | 原始数据加载与预处理                            |
| `intra_driver.py`     | 司机内部稳定性分析（CV、ICC）                   |
| `inter_driver.py`     | 司机间差异性分析（ANOVA/KW、效应量）            |
| `feature_selector.py` | 特征筛选与评级（S/A/B/C/D）（评级标准仅供参考） |
| `report.py`           | 数据集整体质量报告                              |

## 运行顺序

```bash
python intra_driver.py
python inter_driver.py
python feature_selector.py
python report.py
```

## 依赖
pip install numpy scipy