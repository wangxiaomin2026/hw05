# 调试记录 debug_notes

## 问题1：ModuleNotFoundError: No module named 'torchvision'
- 现象：导入 torchvision 失败
- 原因：未安装 torchvision
- 修改：pip install torchvision

## 问题2：MNIST 下载超时/失败
- 现象：数据集下载卡住或报错
- 原因：网络不稳定
- 修改：手动下载 MNIST 并放入 ./data 目录

## 问题3：CUDA out of memory
- 现象：GPU 显存不足
- 原因：batch_size 过大
- 修改：batch_size 从 128 改为 64