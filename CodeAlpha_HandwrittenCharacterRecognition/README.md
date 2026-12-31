# Handwritten Digit Recognition

A CNN trained on MNIST with light rotation and shift augmentation.

## Run

```
pip install -r requirements.txt
python main.py
python predict.py my_digit.png
```

## Results

Test accuracy: 0.9920

![Confusion matrix](confusion_matrix.png)

![Training curve](training_curve.png)
