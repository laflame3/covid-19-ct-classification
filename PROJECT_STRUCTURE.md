# Project Structure

This document describes the organization of the COVID-19 CT Image Classification project.

## Directory Structure

```
covid/
├── code.py                      # Main training script
├── requirements.txt              # Python dependencies
├── README.md                    # Project documentation
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore rules
│
├── data/                        # Dataset directory
│   ├── COVID/                   # COVID-19 positive images (1,252 images)
│   └── non-COVID/               # Non-COVID-19 images (1,229 images)
│
├── results/                     # Training results and visualizations
│   ├── result/                  # Training logs
│   │   ├── efficientNet-b0.txt
│   │   └── efficientNet-b0_None.txt
│   ├── screenshots/            # Training process screenshots
│   │   ├── 截屏2024-02-04 10.50.44.png
│   │   ├── 截屏2024-02-04 10.50.56.png
│   │   ├── 截屏2024-02-04 10.51.12.png
│   │   └── 截屏2024-02-04 10.51.26.png
│   └── README.md               # Results documentation
│
├── runs/                        # TensorBoard logs
│   └── experiment_1/
│       └── events.out.tfevents.*
│
└── docs/                        # Documentation and application materials
    ├── README.md                # Documentation index
    ├── 机器学习技术总结.md      # ML techniques summary
    └── 学习经历描述-申请用.md   # Application essay templates
```

## Directory Descriptions

### Root Directory
- **code.py**: Main Python script containing the complete training pipeline
- **requirements.txt**: List of required Python packages
- **README.md**: Comprehensive project documentation
- **LICENSE**: MIT License with medical use disclaimer
- **.gitignore**: Git ignore rules (excludes docs/, screenshots/, model checkpoints, etc.)

### data/
Contains the CT scan image dataset organized into two classes:
- **COVID/**: COVID-19 positive CT images
- **non-COVID/**: Non-COVID-19 CT images

**Note**: The dataset is not included in the repository. Users need to provide their own dataset following the same structure.

### results/
Contains all training outputs:
- **result/**: Text files with detailed training logs and metrics
- **screenshots/**: Visual screenshots of training process (excluded from GitHub)
- **README.md**: Documentation about the results

### runs/
TensorBoard log files for training visualization. These files are automatically generated during training.

### docs/
Documentation and application materials:
- **机器学习技术总结.md**: Comprehensive technical summary of all ML techniques
- **学习经历描述-申请用.md**: Application essay templates for academic applications

**Note**: The `docs/` directory is excluded from GitHub uploads (see `.gitignore`). These files are for personal use only.

## File Organization Principles

1. **Separation of Concerns**: Code, data, results, and documentation are clearly separated
2. **GitHub-Friendly**: Application materials are excluded from version control
3. **Professional Structure**: Follows common GitHub project organization patterns
4. **Documentation**: Each major directory has its own README for clarity

## What Gets Uploaded to GitHub

The following will be uploaded:
- ✅ Source code (`code.py`)
- ✅ Configuration files (`requirements.txt`, `.gitignore`, `LICENSE`)
- ✅ Main documentation (`README.md`)
- ✅ Training logs (`results/result/*.txt`)
- ✅ Project structure documentation

The following will **NOT** be uploaded:
- ❌ Application documents (`docs/`)
- ❌ Screenshots (`results/screenshots/`)
- ❌ Model checkpoints (`*.pt` files)
- ❌ Dataset (`data/` - unless you uncomment in `.gitignore`)
- ❌ TensorBoard logs (`runs/`)

## Usage

1. **For Development**: Use the main `README.md` for project setup and usage
2. **For Applications**: Check `docs/` folder for essay templates and technical summaries
3. **For Results**: Check `results/README.md` for performance metrics and logs

