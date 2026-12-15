import unittest

from main import LABELS, demo, evaluate, make_data, predict_label, train_model
from sklearn.model_selection import train_test_split


class TestData(unittest.TestCase):
    def test_shapes(self):
        X, y = make_data(n_samples=100)
        self.assertEqual(X.shape, (100, 4))
        self.assertEqual(y.shape, (100,))

    def test_two_classes(self):
        _, y = make_data()
        self.assertEqual(set(y.tolist()), {0, 1})

    def test_deterministic(self):
        X1, y1 = make_data()
        X2, y2 = make_data()
        self.assertTrue((X1 == X2).all())
        self.assertTrue((y1 == y2).all())


class TestModel(unittest.TestCase):
    def setUp(self):
        X, y = make_data()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        self.model = train_model(self.X_train, self.y_train)

    def test_accuracy_above_threshold(self):
        self.assertGreater(evaluate(self.model, self.X_test, self.y_test), 0.8)

    def test_predict_label_valid(self):
        self.assertIn(predict_label(self.model, self.X_test[0]), LABELS.values())

    def test_demo_runs(self):
        self.assertGreater(demo(), 0.8)


if __name__ == "__main__":
    unittest.main()
