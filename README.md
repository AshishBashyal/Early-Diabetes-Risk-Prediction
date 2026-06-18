# Early Prediction of Diabetes Risk Using Machine Learning

This project predicts the likelihood of diabetes using the Pima Indians Diabetes dataset. It includes a complete Machine Learning pipeline and a simple, interactive web front-end built with Streamlit.

## Features
- **Machine Learning Models**: Includes pre-trained Logistic Regression and Decision Tree models.
- **Interactive Web Interface**: A Streamlit application that allows users to input health metrics and instantly view their diabetes risk.
- **Risk Probability**: Calculates and visualizes the percentage risk of diabetes.

## Project Structure
- `data/`: Contains the dataset used for training (`diabetes.csv`).
- `notebooks/`: Jupyter notebooks for exploratory data analysis (EDA) and initial experiments.
- `src/`: Modular Python code including data preprocessing, model training, and evaluation scripts.
- `models/`: Serialized pre-trained machine learning models (`.pkl` files).
- `app.py`: The Streamlit front-end application.
- `requirements.txt`: List of Python dependencies required to run the project.

## Installation

1. Clone this repository or navigate to the project directory.
2. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Web Application
To start the Streamlit front-end, run the following command from the root of the project:

```bash
streamlit run app.py
```

This will open the application in your default web browser (usually at `http://localhost:8501`).
1. Enter the patient's information (Age, Height, Weight, Glucose, etc.).
2. The application will automatically calculate the BMI.
3. Click **Predict Diabetes Risk** to view the results, which include the categorical prediction and a percentage risk level.

### Retraining the Models
If you want to train the models yourself or modify the training process, you can use the modular code in the `src/` directory or follow along with the experiments in the `notebooks/` directory.

## About the Data
The dataset used in this project is the Pima Indians Diabetes Database. The models have been trained to find patterns in features like Glucose levels, BMI, Insulin, and Age to predict the onset of diabetes.
