# Multi-Agent Reinforcement Learning (MARL) for Cross-View Network

This project contains the feature extraction of the Cross-View Network and the training and testing pipeline of Multi-Agent Reinforcement Learning (MARL). The project is primarily designed to run on the Huawei Ascend NPU environment.

## Running Directory

Before executing the following commands, please ensure you are in the project's root directory (the directory containing `train.py` and `extract_features.py`):

```bash
cd /root/duoshijiao_code
```

## Execution Pipeline

To ensure the program runs correctly, please strictly follow the steps below in sequence:

### 1. Train the Base Model (Cross-View Net)
Run distributed training on the Cross-View Network using 7 NPU cards.
```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5,6,7 torchrun --nproc_per_node=7 train.py
```

### 2. Extract Features
Use the trained model to extract features, preparing the pre-extracted feature data (usually saved in `marl/vit_features.pth`) for the subsequent MARL training.
```bash
ASCEND_RT_VISIBLE_DEVICES=1 python extract_features.py
```

### 3. Train the MARL Model
Based on the extracted features, use 3 NPU cards to perform distributed training of the multi-agent reinforcement learning model. 
If you are already in the `marl` directory, run directly:
```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=3 --master_port=29505 train_marl.py
```
If you are in the project root directory, please execute:
```bash
cd marl
ASCEND_RT_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=3 --master_port=29505 train_marl.py
```

### 4. Test the MARL Model
Load the trained model and evaluate the reinforcement learning agents.
Run directly in the `marl` directory:
```bash
ASCEND_RT_VISIBLE_DEVICES=1 python test_marl.py
```

---

## Additional Notes
- Before running, please make sure the required libraries and dependencies for the Ascend environment (e.g., PyTorch For Ascend, environment configuration) are properly installed or loaded.
- You can freely modify the configuration files (e.g., `train_config.yaml` or `marl/marl_config.yaml`) at any time to adjust the hyperparameters.
