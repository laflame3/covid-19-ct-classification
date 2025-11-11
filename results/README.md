# Results

This directory contains training results and visualizations.

## Directory Structure

```
results/
├── result/              # Training logs and metrics
│   ├── efficientNet-b0.txt
│   └── efficientNet-b0_None.txt
└── screenshots/         # Training process screenshots
    ├── 截屏2024-02-04 10.50.44.png
    ├── 截屏2024-02-04 10.50.56.png
    ├── 截屏2024-02-04 10.51.12.png
    └── 截屏2024-02-04 10.51.26.png
```

## Training Logs

The `result/` directory contains detailed training logs:
- **efficientNet-b0.txt**: Training logs with accuracy, loss, and other metrics for each epoch
- **efficientNet-b0_None.txt**: Training logs without mixup augmentation

## Screenshots

The `screenshots/` directory contains visualizations of:
- Training curves
- Model performance metrics
- TensorBoard visualizations

## Performance Summary

Final validation set performance (Epoch 40):
- **Accuracy**: 94.07%
- **Precision**: 96.36%
- **Recall**: 91.38%
- **F1 Score**: 93.81%
- **AUC**: 0.9925

