# sklearn-classifier

Train your first machine learning model in 5 lines with scikit-learn.

A `DecisionTreeClassifier` learns to separate two classes (labelled "spam" /
"not spam") from simple numeric features, then is scored on held-out data it
never saw during training.

## Run it

```bash
pip install -r requirements.txt
python main.py --demo
```

Output:

```
Accuracy: <printed at runtime>
Sample message -> <spam / not spam>
```

## The 5 lines that matter

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

## Tests

```bash
python -m unittest test_main -v
```

## Honest limits

The data is synthetic (`make_classification`, fixed seed) — four numeric
features, not real messages. The scikit-learn API (`fit`, `predict`,
`accuracy_score`) is exactly what you would use on a real dataset; swap
`make_data()` for your own CSV and the rest stays the same.

## Related

- TikTok: [@tensoricaisolutions](https://www.tiktok.com/@tensoricaisolutions) — daily AI/ML skills videos
