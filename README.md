# Fraud Detection

Finding rare fraud in two datasets: real credit card transactions and simulated online payments.

Fraud is hard to detect because it is so rare: only 0.17% of the card payments here are fraudulent. A model can catch most of it and still be useless, because it also flags thousands of genuine payments. This project compares ways to deal with that. On credit cards, the final model catches 80 of 98 frauds with only 4 false alarms, where a simple baseline raises 2,240.

## Results

Scores on the 20% of payments held back for the final test:

| | Precision | Recall | Frauds caught | False alarms |
|---|---|---|---|---|
| Credit cards, baseline | 3.8% | 90.8% | 89 of 98 | 2,240 |
| **Credit cards, final model** | **95.2%** | **81.6%** | **80 of 98** | **4** |
| Online payments, baseline | 0.9% | 85.5% | 1,405 of 1,643 | 160,312 |
| **Online payments, final model** | **54.7%** | **31.0%** | **510 of 1,643** | **422** |

- **Baseline:** XGBoost with default settings, undersampling and a 0.5 cut-off.
- **Final model:** tuned XGBoost with class weights and a cut-off chosen on validation data.
- **Precision** is the share of flagged payments that were really fraud. **Recall** is the share of frauds that were caught.

Accuracy isn't used, because a model that never flags anything would be 99.8% accurate on the card payments.

## The two datasets compared

| | Credit cards | Online payments |
|---|---|---|
| Source | Real, two days in 2013 | Simulated |
| Payments | 284,807 | 6,362,620 |
| Frauds | 492 (0.17%) | 8,213 (0.13%) |
| What the model sees | 28 anonymised columns, amount and hour | Payment type, amount and hour |
| Best model | XGBoost | XGBoost |
| Final PR AUC | 0.87 | 0.34 |

PR AUC sums up precision and recall across every cut-off, from 0 to 1. Higher is better.

The same method works well on one dataset and poorly on the other. Size isn't the reason, as the online dataset is 22 times larger. The difference is what the model can see: the card data has 28 detailed columns, while the online data has little beyond the type, amount and hour once the leaked columns are removed. With those columns put back, the online score on validation data jumps from 0.36 to 0.95, but only because they give away the answer.

## What I found

**1. Undersampling is a poor way to balance this data.** It evens out the classes by discarding genuine payments, which leaves 566 of 170,291 card payments to learn from. The model sees so few genuine payments that it flags thousands of them. Class weights keep every payment and make each missed fraud count more.

![PR AUC by balancing method for both datasets](results/balancing.png)

SMOTE and class weights score about the same. I chose class weights because they add no artificial data.

**2. The online dataset gives away the answer.** In this simulation, one rule catches 8,008 of 8,213 frauds with 0 false alarms: the payment equals the sender's whole balance and leaves the account empty. The author of the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) it comes from warns that the balance columns must not be used for fraud detection. I left them out, which makes the task much harder and the score honest.

**3. A running clock misleads the model.** Both files count time from the first payment, so a model can memorise which past hours had fraud. I use the hour of the day instead. Trained on earlier online payments and tested on later ones, this scores a PR AUC of 0.38, against 0.20 with the running clock.

**4. The cut-off matters.** A cut-off of 0.5 means little when fraud is this rare. I use the one with the best F1 score on validation data.

## How it was tested

- Payments are split into 60% training, 20% validation and 20% test, each with nearly the same fraud rate.
- Rows that repeat across the splits are removed from training and validation.
- Models, settings and cut-offs were chosen on training and validation data. The test set was used only for the final scores.
- XGBoost beat Logistic Regression and Random Forest on validation data for both datasets.

## Limitations

- The credit card test has only 98 frauds, so the results have a wide margin: precision is likely between 90% and 99%, and recall between 73% and 89%.
- The final credit card model catches 9 fewer frauds than the baseline. Whether that is worth 2,236 fewer false alarms depends on what each mistake costs.
- The online payments are simulated, and the final model misses most of that fraud.
- The credit card data covers two days in 2013 and its columns are anonymised, so these scores would not carry over to a live system.

## Run it

Needs Python 3.13. On a Mac, XGBoost may also need `brew install libomp`.

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download [creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and the [online payments file](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset), then unzip both into a `data` folder.

Then run these in order. Replace `credit` with `online` for the other dataset.

| Command | What it does |
|---|---|
| `python imbalance.py credit` | Compares the balancing methods |
| `python imbalance.py online --balances` | Repeats it with the leaked balance columns |
| `python compare_models.py credit` | Compares three models |
| `python tune.py credit` | Chooses the XGBoost settings |
| `python final.py credit` | Scores the baseline and the final model on the test set |
| `python leaks.py` | Measures the leak and the clock problem in the online data |
| `python chart.py` | Draws the chart, once both datasets have been run |
| `python -m pytest` | Runs the tests |

Results are saved in `results/`, and a test checks the main numbers in this README against them.

## Data

- **Credit cards:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group at ULB, under the Open Database License.
- **Online payments:** [Online Payments Fraud Detection](https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset), generated by the PaySim simulator, under CC BY-NC-SA 4.0.

Neither dataset is included in this repository.
