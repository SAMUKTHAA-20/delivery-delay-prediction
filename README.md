# Delivery Delay Prediction

## About
This repository contains the code and resources for a shipment delay prediction model using LSTM and GRU neural networks. The goal of this project is to accurately predict potential delays in logistics shipments to improve supply chain efficiency and customer satisfaction.

## Features
- **Data Preprocessing**: Handling of categorical features, missing values, and data scaling.
- **Imbalanced Data Handling**: Oversampling of minority class using `resample` to address class imbalance.
- **Model Training**: Implementation and training of LSTM and GRU neural networks.
- **Hyperparameter Tuning**: Utilizes `keras-tuner` for optimizing model parameters.
- **Model Evaluation**: Comprehensive evaluation using accuracy, confusion matrix, classification report, and ROC curves.
- **Model Persistence**: Saving trained models and scalers for future use.

## Installation

To get a local copy up and running, follow these simple steps.

### Prerequisites
Make sure you have Python [3.x] installed. It's recommended to use a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
Dependencies
Install the required Python packages:

pip install -r requirements.txt
(If you don't have a requirements.txt file, you can create one with pip freeze > requirements.txt after installing your packages, or list them manually here: pandas scikit-learn tensorflow keras-tuner matplotlib)

Usage
Clone the repository:

git clone [repository-url]
cd [repository-name]
Prepare your dataset: Ensure your shipments1.csv file is located at /content/drive/MyDrive/ML DATASET/shipments1.csv or update the path in the notebook.

Run the Jupyter Notebook: Open the [your-notebook-name.ipynb] notebook (e.g., in Google Colab or Jupyter Lab) and run all cells sequentially.

jupyter notebook
The notebook covers:

Data Loading and Initial Inspection
Data Cleaning and Preprocessing
Feature Engineering
Data Splitting
Model Definition (LSTM and GRU)
Hyperparameter Tuning with KerasTuner
Model Training and Evaluation
Model Saving and Download
Dataset
The dataset used for this project is shipments1.csv, located at /content/drive/MyDrive/ML DATASET/shipments1.csv. It contains various features related to logistics shipments, including:

movement_id, shipment_id, container_id, customer_id
carrier_name
origin_port, origin_city, origin_country
destination_port, destination_city, destination_country
scheduled_departure_date, actual_departure_date
scheduled_arrival_date, actual_arrival_date
transit_duration_hours
container_type, cargo_type
shipment_value_usd
temperature_celsius, humidity_percent
delay_duration_hours, delay_penalty_rate_usd_per_hr, total_delay_penalty_usd
is_damaged, late_arrival_flag
Model Architecture
LSTM Model
The primary model is built using a Sequential Keras model with LSTM layers:

Input Layer: LSTM with input_shape=(1, X_train.shape[2]).
Hidden Layers: Two LSTM layers (64 and 32 units respectively) with Dropout (0.2).
Output Layer: Dense layer with a single unit and sigmoid activation for binary classification.
Compilation: Adam optimizer, binary_crossentropy loss, and accuracy metric.
GRU Model
A GRU model was also implemented for comparison:

Input Layer: GRU layer (64 units) with input_shape=(1, X_train.shape[2]).
Output Layer: Dense layer with a single unit and sigmoid activation.
Compilation: Adam optimizer, binary_crossentropy loss, and accuracy metric.
Results
The models were evaluated based on accuracy, precision, recall, f1-score, and ROC AUC.

(Example output from your notebook:)

              precision    recall  f1-score   support

           0       0.95      0.98      0.96     62725
           1       0.82      0.64      0.72      9073

    accuracy                           0.94     71798
   macro avg       0.89      0.81      0.84     71798
weighted avg       0.93      0.94      0.93     71798

Model Accuracy: 0.9375
The LSTM model achieved an accuracy of approximately 93.75% on the test set, demonstrating good performance in predicting shipment delays. The ROC curve further illustrates the model's ability to distinguish between delayed and non-delayed shipments.

Contributing
Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any contributions you make are greatly appreciated.

Fork the Project
Create your Feature Branch (git checkout -b feature/AmazingFeature)
Commit your Changes (git commit -m 'Add some AmazingFeature')
Push to the Branch (git push origin feature/AmazingFeature)
Open a Pull Request
