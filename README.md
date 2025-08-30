# Cardio Disease Classification

This project is focused on building and evaluating machine learning models for the classification of cardiovascular disease. It provides data analysis, preprocessing, model development and evaluation, leveraging Python's data science stack to predict the existence of cardiovascular disease from a dataset.

## Project Structure

- `cadio_desease.ipynb`: Main Jupyter notebook for exploratory data analysis, feature engineering, and modeling.
- `solution.ipynb`: (If present) Additional or reference notebook for alternative solutions or extended analysis.
- `data.csv`: Dataset containing patient data for cardiovascular disease classification.
- `utils.py`: Utility functions to support data loading, processing, metrics, or model helper tasks.
- `lab_utils_common.py`: Common helper functions and classes used across notebooks/scripts.
- `public_tests.py`: Tests to verify correctness of solutions and code utility functions.
- `deeplearning.mplstyle`: Matplotlib style file for consistent plotting aesthetics.

## Requirements

- Python 3.x
- Jupyter Notebook or JupyterLab
- Recommended libraries (install with pip or conda):
    - numpy
    - pandas
    - matplotlib
    - scikit-learn
    - seaborn
    - (Others as required by utility scripts or notebooks)

## Usage

1. Clone or download this repository.
2. Ensure all dependencies are installed.
3. Open `cadio_desease.ipynb` in Jupyter.
4. Execute the code cells in order to:
    - Analyze the dataset
    - Preprocess the features
    - Train and evaluate machine learning models
    - Visualize the results

## Data

The provided `data.csv` file contains anonymized patient features and a target column indicating presence or absence of cardiovascular disease. More details about the specific columns can be found and explored in the notebook.

## Custom Utilities
- The `utils.py` and `lab_utils_common.py` files provide custom helper functions to streamline data processing and modeling.
- If you wish to use or extend model utilities, refer to these scripts for reusable code snippets.

## Testing
- `public_tests.py` contains example tests to verify functionality of some notebook solutions and utility functions.

## License
This project is for educational and demonstration purposes.
