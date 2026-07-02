# i2i-Academy-AppliedDataScience-3
A machine learning classification pipeline comparing multiple scikit-learn models on the Breast Cancer Wisconsin dataset.

# Machine Learning Classification Pipeline

This project demonstrates an end-to-end machine learning classification pipeline using the Breast Cancer Wisconsin dataset. The goal of the project is to load a classification dataset, prepare the data, train multiple machine learning models, evaluate their performances, and select the best model based on the results.

The project was developed using Google Colab, which is a cloud-based Jupyter Notebook environment. Colab was used because it allows the code to be written, executed, and demonstrated easily without requiring a local setup such as VS Code or Anaconda. Since the assignment accepts either a Python script or a Jupyter Notebook, using Google Colab is suitable for this project. The notebook was also downloaded as both `.ipynb` and `.py` files for submission.

## Dataset

The dataset used in this project is the Breast Cancer Wisconsin dataset, which is available directly from the `scikit-learn` library. It is a binary classification dataset used to predict whether a tumor is malignant or benign based on numerical medical measurements.

The dataset contains 30 numerical features related to cell nuclei measurements. Since the dataset is included in `scikit-learn`, no external CSV file was needed. This makes the project easier to run and reproduce.

## Methodology

First, the dataset was loaded and converted into a pandas DataFrame. The data was checked for missing values, and no missing values were found. The features and target variable were separated into `X` and `y`.

The dataset was split into training and testing sets using an 80/20 split. This means that 80% of the data was used to train the models, while 20% was used to test them on unseen data. Feature scaling was applied using `StandardScaler` because some models, such as Logistic Regression and k-Nearest Neighbors, are sensitive to the scale of numerical features.

Three classification algorithms from `scikit-learn` were used:

* Logistic Regression
* Random Forest Classifier
* k-Nearest Neighbors

All models were trained on the same training data and evaluated on the same testing data to make the comparison fair.

## Results

The model results were as follows:

| Model                    | Accuracy Score |
| ------------------------ | -------------: |
| Logistic Regression      |         0.9737 |
| Random Forest Classifier |         0.9649 |
| k-Nearest Neighbors      |         0.9474 |

The confusion matrix for Logistic Regression was:

``text
[[41  2]
 [ 1 70]]
```

The confusion matrix for Random Forest was:

``text
[[40  3]
 [ 1 70]]
```

The confusion matrix for k-Nearest Neighbors was:

``text
[[40  3]
 [ 3 68]]
```

Based on these results, Logistic Regression performed the best. It achieved the highest accuracy score and made the fewest incorrect predictions. Random Forest also performed very well, but it made one more incorrect prediction than Logistic Regression. k-Nearest Neighbors had the lowest accuracy among the three models, although it still produced a strong result.

## Conclusion

Logistic Regression was selected as the best model for this dataset because it achieved the highest accuracy score of approximately 97.37%. The Breast Cancer Wisconsin dataset contains clean numerical features, and these features appear to be separated effectively by a linear model. Feature scaling also helped the model perform well.

This project shows that no algorithm is always the best for every dataset. Even though Random Forest is often a powerful model, Logistic Regression performed slightly better in this specific case. Therefore, comparing multiple algorithms is an important part of building a reliable machine learning pipeline.

## Files Included

* `ml_classification_pipeline.ipynb`: Google Colab notebook version of the project.
* `ml_classification_pipeline.py`: Python script version downloaded from Colab.
* `screen_recording.mp4`: Screen recording demonstrating that the code works.
* `README.md`: Project explanation, methodology, results, and conclusion.

## How to Run

Open the `.ipynb` file in Google Colab and select:

``text
Runtime → Run all
```

The notebook will load the dataset, prepare the data, train the models, and print the accuracy score and confusion matrix for each model. No external dataset download is required.
