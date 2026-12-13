# Food Wastage Prediction System

Machine learning system jo Python aur scikit-learn se food wastage predict karta hai.

## Install
pip install -r requirements.txt

## Usage

1. Dataset banao:
python main.py generate

2. Model train karo:
python main.py train

3. Prediction karo:
python main.py predict --day-of-week 0 --month 12 --footfall 200 --food Rice --prepared 50

(day-of-week: 0 = Monday ... 6 = Sunday)

## Results
- MAE: 1.866
- RMSE: 2.413
- R2: 0.695

Example: 50 kg Rice prepared par predicted wastage 13.96 kg (27.9%).

## Tests
pytest

## Folder Structure
- data/ : dataset
- food_waste/ : main code
- models/ : trained model
- reports/ : results aur reports
- tests/ : test files
