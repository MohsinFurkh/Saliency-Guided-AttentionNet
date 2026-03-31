"""
config.py
=========
Central configuration constants for the SGAN project (Section 3.5.2).
Edit only this file to change hyper-parameters across the whole codebase.
"""

# Image dimensions
IMG_SIZE  = (224, 224)
IMG_SHAPE = (224, 224, 3)

# Training hyper-parameters
BATCH_SIZE  = 16
EPOCHS      = 5
LR          = 1e-4
N_FOLDS     = 5
DROPOUT     = 0.5
DENSE_UNITS = 512
ATT_FILTERS = 512   # filters in the Adaptive Attention Integration Block

# Dataset paths (Kaggle layout — override in main.py if needed)
DATA_DIR = '/kaggle/input/datasets/mohsinfurkh/busi-classification-dataset/BUSI'
SGAN_SAVE_DIR    = '/kaggle/working/sgan_results'
COMPARE_SAVE_DIR = '/kaggle/working/comparison_results'

# Class folder names in the BUSI dataset
CLASS_FOLDERS = ['benign', 'malignant']
IMAGE_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
