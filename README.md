# AlexNet in PyTorch

I reimplemented AlexNet to understand how its convolution, pooling, and fully connected layers fit together. I used the ISIC 2016 Task 3 dataset to practice adapting the architecture for binary image classification and to run the model through training and evaluation.

The model takes a `224 × 224` RGB image. Five convolutional layers and three max-pooling operations reduce it to a `256 × 6 × 6` feature map. The classifier flattens those 9,216 features and produces two logits, one for benign and one for malignant.

## Setup

With Python 3.12 in an active environment, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train and evaluate

Point `--data_dir` at the folder containing the extracted ISIC 2016 Task 3 images and ground-truth CSVs. The dataset must be provided separately.

```text
isic2016-task3/
├── ISBI2016_ISIC_Part3_Training_Data/
├── ISBI2016_ISIC_Part3_Training_GroundTruth.csv
├── ISBI2016_ISIC_Part3_Test_Data/
└── ISBI2016_ISIC_Part3_Test_GroundTruth.csv
```

```bash
python main.py --data_dir /path/to/isic2016-task3
```

The script prints training loss each epoch, evaluates the final model on the test set, and prints test accuracy and a confusion matrix. It saves `training_loss.png` in the directory where you run the command.
