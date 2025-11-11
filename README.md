# COVID-19 CT Image Classification

A deep learning project for automatic classification of COVID-19 from chest CT scan images using EfficientNet-B0. This project implements transfer learning to achieve high accuracy on a relatively small medical imaging dataset.

## Overview

This project classifies chest CT scans into COVID-19 positive or negative cases. Using a pre-trained EfficientNet-B0 model fine-tuned on 2,481 CT images, the system achieves 94.07% validation accuracy and 0.9925 AUC score.

The implementation includes data augmentation, ensemble learning through voting mechanisms, and comprehensive evaluation metrics. Training progress is logged using TensorBoard for visualization.

## Features

- Transfer learning with ImageNet pre-trained EfficientNet-B0
- Data augmentation (random crop, horizontal flip, color jitter)
- Ensemble learning via voting across multiple epochs
- Comprehensive metrics: accuracy, precision, recall, F1-score, and AUC
- TensorBoard integration for training visualization

## Tech Stack

- PyTorch for deep learning framework
- EfficientNet-B0 architecture
- torchvision for image transformations
- scikit-learn for evaluation metrics
- TensorBoard for training visualization

## Project Structure

```
covid/
├── code.py                    # Main training script
├── data/                      # Dataset directory
│   ├── COVID/                # COVID-19 positive images (1,252)
│   └── non-COVID/            # Non-COVID-19 images (1,229)
├── results/                   # Training results
│   ├── result/               # Training logs
│   └── screenshots/          # Training visualizations
├── runs/                      # TensorBoard logs
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

For detailed structure information, see [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

## Setup

### Requirements

- Python 3.7 or higher
- CUDA-capable GPU (recommended, 8GB+ VRAM for batch_size=8)
- PyTorch with CUDA support

### Installation

Clone the repository and install dependencies:

```bash
git clone <your-repo-url>
cd covid
pip install -r requirements.txt
```

Or install manually:

```bash
pip install torch torchvision
pip install efficientnet-pytorch
pip install scikit-learn scikit-image tensorboard
pip install tqdm pandas numpy matplotlib pillow
```

## Dataset

The dataset consists of 2,481 CT scan images:
- COVID-19 positive: 1,252 images
- Non-COVID-19: 1,229 images

### Data Split

- Training set: 425 images (191 COVID + 234 non-COVID)
- Validation set: 120 images (60 COVID + 60 non-COVID)
- Test set: 1,936 images (941 COVID + 995 non-COVID)

### Preprocessing

Images are resized to 224×224 pixels and normalized using statistics computed from the training set:
- Mean: [0.45271412, 0.45271412, 0.45271412]
- Std: [0.33165374, 0.33165374, 0.33165374]

### Data Augmentation

During training, the following augmentations are applied:
- Random resized crop (scale 0.5-1.0)
- Random horizontal flip
- Color jitter (brightness and contrast: 0.2)

## Usage

### Prepare Data

Organize your CT images in the following structure:

```
data/
├── COVID/
│   ├── image1.png
│   ├── image2.png
│   └── ...
└── non-COVID/
    ├── image1.png
    ├── image2.png
    └── ...
```

### Train Model

Run the training script:

```bash
python code.py
```

### Training Configuration

Key training parameters (modifiable in code.py):
- Batch size: 8
- Learning rate: 0.0001
- Optimizer: Adam
- Learning rate scheduler: CosineAnnealingLR (T_max=10)
- Total epochs: 40
- Voting interval: Every 10 epochs for ensemble evaluation

### Monitor Training

Launch TensorBoard to visualize training progress:

```bash
tensorboard --logdir=runs/experiment_1
```

Open `http://localhost:6006` in your browser.

## Results

### Validation Performance (Epoch 40)

| Metric | Value |
|--------|-------|
| Accuracy | 94.07% |
| Precision | 96.36% |
| Recall | 91.38% |
| F1-Score | 93.81% |
| AUC | 0.9925 |

Training accuracy improved from 72% to 99%+ over 40 epochs. The model shows stable performance on the validation set with consistently increasing AUC values.

Detailed training logs are available in `results/result/efficientNet-b0.txt`.

## Model Architecture

The model uses EfficientNet-B0 pre-trained on ImageNet:
- Input size: 224×224×3
- Output classes: 2 (COVID-19 / non-COVID-19)
- Parameters: ~5.3M

### Training Strategy

1. **Transfer Learning**: Initialize with ImageNet pre-trained weights
2. **Data Augmentation**: Increase data diversity to prevent overfitting
3. **Ensemble Learning**: Aggregate predictions across multiple epochs using voting
4. **Learning Rate Scheduling**: Cosine annealing for adaptive learning rate adjustment

## Code Overview

The main components include:

- `CovidCTDataset`: Custom dataset class supporting data augmentation and preprocessing
- `train()`: Training loop with loss computation and backpropagation
- `val()`: Validation function computing performance metrics
- `test()`: Final model evaluation on test set

### Evaluation Metrics

The implementation computes standard classification metrics:
- Accuracy: (TP + TN) / (TP + TN + FP + FN)
- Precision: TP / (TP + FP)
- Recall: TP / (TP + FN)
- F1-Score: 2 × (Precision × Recall) / (Precision + Recall)
- AUC: Area under the ROC curve

## Applications

This project demonstrates:
- Medical image classification using deep learning
- Transfer learning on small datasets
- Practical implementation of CNN architectures
- Evaluation of classification models in medical imaging

## Important Notes

**Medical Disclaimer**: This project is for research and educational purposes only. It should NOT be used for actual clinical diagnosis or medical decision-making.

- Dataset: You need to provide your own CT scan dataset following the structure above
- GPU: GPU acceleration is recommended; CPU training will be significantly slower
- Memory: If you encounter out-of-memory errors, reduce the batch size

## Future Improvements

Potential enhancements:
- Support for additional architectures (ResNet, DenseNet, Vision Transformer)
- Cross-validation implementation
- Confusion matrix visualization
- Model inference API
- Explainability analysis (Grad-CAM, attention visualization)
- Multi-class classification (normal/COVID-19/other pneumonia)
- Code refactoring for better maintainability

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

**Medical Use Disclaimer**: This software is provided for research and educational purposes only. The authors are not responsible for any medical decisions made based on this software.

## Author

Travis Li

## Acknowledgments

- EfficientNet paper authors: Mingxing Tan and Quoc V. Le
- PyTorch development team
- Contributors to COVID-19 CT scan datasets

## References

- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML 2019*.
- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
