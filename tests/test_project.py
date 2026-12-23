"""실제 데이터 없이 인공 자료로 실행되는 테스트."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (FEATURES, KAGGLE_CODING, TARGET, convert_kaggle, load_frame, load_survey)
from src.evaluation import group_folds, metrics, sequential_split
from src.train import benchmark


def synthetic():
    rng = np.random.default_rng(10)
    frame = pd.DataFrame(rng.integers(0, 3, (180, 9)), columns=FEATURES)
    frame[TARGET] = (frame[FEATURES[1]] == 2).astype(int)
    return pd.concat([frame, frame.iloc[:20]], ignore_index=True)


class DataTests(unittest.TestCase):
    def test_extra_column_is_rejected(self):
        with self.assertRaises(ValueError):
            load_frame(synthetic().assign(private_id=1))

    def test_kaggle_conversion(self):
        first = {c: next(iter(coding)) for c, (_, coding) in KAGGLE_CODING.items()}
        raw = pd.DataFrame([{**first, "Timestamp": "x"},
                            {**first, "Timestamp": "y", "Suicide attempt": "Not interested to say",
                             "Feeling of guilt": "", "Feeling anxious": "Yes"}])
        out = convert_kaggle(raw)
        self.assertEqual(list(out.columns), FEATURES + [TARGET])
        self.assertEqual(out.loc[1, ["자살 시도", "죄책감", TARGET]].tolist(), [0, 2, 1])

    def test_kaggle_unknown_answer_is_rejected(self):
        raw = pd.DataFrame([{c: next(iter(coding)) for c, (_, coding) in KAGGLE_CODING.items()}])
        raw["Age"] = "99-100"
        with self.assertRaises(ValueError):
            convert_kaggle(raw)

    def survey(self, rows):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "survey.csv"
        columns = ["타임스탬프", "나이"] + [f"문항{i}" for i in range(8)]
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")
        return path

    def test_survey_coding_and_repeats(self):
        row = ["t1", 4, "네", "아니오", "가끔", "네", "네", "네", "네", "아니오"]
        answers, repeated = load_survey(self.survey([row, row]))
        self.assertEqual(answers.iloc[0].tolist(), [4, 1, 0, 2, 1, 1, 1, 1, 0])
        self.assertEqual(repeated.tolist(), [False, True])

    def test_survey_error_does_not_reveal_answer(self):
        with self.assertRaises(ValueError) as caught:
            load_survey(self.survey([["t1", 4, "비밀응답"] + ["네"] * 7]))
        self.assertNotIn("비밀응답", str(caught.exception))


class EvaluationTests(unittest.TestCase):
    def test_sequential_split_matches_2023(self):
        train, test = sequential_split(1503)
        self.assertEqual((len(train), len(test)), (1052, 451))
        self.assertEqual(test[0], 1052)

    def test_groups_do_not_cross_folds(self):
        x, y, g = load_frame(synthetic())
        folds = group_folds(x, y, g)
        self.assertEqual(sorted(i for _, b in folds for i in b), list(range(200)))
        for a, b in folds:
            self.assertFalse(set(g[a]) & set(g[b]))

    def test_metrics(self):
        result = metrics(np.array([0, 0, 1, 1]), np.array([.1, .9, .9, .2]))
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["accuracy"], .5)

    def test_benchmark(self):
        result = benchmark(*load_frame(synthetic()))
        self.assertEqual(result["train_rows"] + result["test_rows"], 200)
        self.assertIn(result["selected"], result["validation"])


class NetworkTests(unittest.TestCase):
    def test_dropout_model_is_actually_trained(self):
        """2023년 오류(다른 모델에 fit 호출)가 되살아나지 않는지 확인한다."""
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("TensorFlow 미설치")
        from src.reproduce_2023 import train_network
        x, y, _ = load_frame(synthetic())
        x, y = x.to_numpy(dtype="float32"), y.to_numpy()
        result = train_network(("grouped", "dropout_adam", 3, 0, x, y, x, y, None))
        self.assertLess(result["loss"], result["untrained_loss"])
        self.assertGreater(result["accuracy"], .8)


if __name__ == "__main__":
    unittest.main()
