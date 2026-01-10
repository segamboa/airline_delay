import unittest
import pandas as pd

from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from challenge.model import DelayModel
import tempfile
import os
from challenge.model import save_model, load_model


class TestModel(unittest.TestCase):

    FEATURES_COLS = ['OPERA_Aerolineas Argentinas', 'OPERA_Aeromexico', 'OPERA_Air Canada',
                    'OPERA_Air France', 'OPERA_Alitalia', 'OPERA_American Airlines',
                    'OPERA_Austral', 'OPERA_Avianca', 'OPERA_British Airways', 'OPERA_Copa Air',
                    'OPERA_Delta Air', 'OPERA_Gol Trans', 'OPERA_Grupo LATAM', 'OPERA_Iberia',
                    'OPERA_JetSmart SPA', 'OPERA_K.L.M.', 'OPERA_Lacsa',
                    'OPERA_Latin American Wings', 'OPERA_Oceanair Linhas Aereas',
                    'OPERA_Plus Ultra Lineas Aereas', 'OPERA_Qantas Airways',
                    'OPERA_Sky Airline', 'OPERA_United Airlines', 'TIPOVUELO_I', 'TIPOVUELO_N',
                    'MES_1', 'MES_2', 'MES_3', 'MES_4', 'MES_5', 'MES_6', 'MES_7', 'MES_8', 'MES_9',
                    'MES_10', 'MES_11', 'MES_12']

    TARGET_COL = [
        "delay"
    ]


    def setUp(self) -> None:
        super().setUp()
        self.model = DelayModel()
        self.data = pd.read_csv(filepath_or_buffer="data/data.csv")
        

    def test_model_preprocess_for_training(
        self
    ):
        features, target = self.model.preprocess(
            data=self.data,
            target_column="delay"
        )

        assert isinstance(features, pd.DataFrame)
        assert features.shape[1] == len(self.FEATURES_COLS)
        assert set(features.columns) == set(self.FEATURES_COLS)

        assert isinstance(target, pd.DataFrame)
        assert target.shape[1] == len(self.TARGET_COL)
        assert set(target.columns) == set(self.TARGET_COL)


    def test_model_preprocess_for_serving(
        self
    ):
        if not hasattr(self.model, "_preprocessor") or self.model._preprocessor is None:
            features, target = self.model.preprocess(
                data=self.data,
                target_column="delay"
            )

            _, features_validation, _, target_validation = train_test_split(features, target, test_size = 0.33, random_state = 42)

            self.model.fit(
                features=features,
                target=target
            )
        features = self.model.preprocess(
            data=self.data
        )

        assert isinstance(features, pd.DataFrame)
        assert features.shape[1] == len(self.FEATURES_COLS)
        assert set(features.columns) == set(self.FEATURES_COLS)


    def test_model_fit(
        self
    ):
        features, target = self.model.preprocess(
            data=self.data,
            target_column="delay"
        )

        _, features_validation, _, target_validation = train_test_split(features, target, test_size = 0.33, random_state = 42)

        self.model.fit(
            features=features,
            target=target
        )

        predicted_target = self.model._model.predict(
            features_validation
        )

        report = classification_report(target_validation, predicted_target, output_dict=True)
        
        assert report["0"]["recall"] < 0.60
        assert report["0"]["f1-score"] < 0.72
        assert report["1"]["recall"] > 0.60
        assert report["1"]["f1-score"] > 0.30


    def test_model_predict(
        self
    ):
        if not hasattr(self.model, "_preprocessor") or self.model._preprocessor is None:
            features, target = self.model.preprocess(
                data=self.data,
                target_column="delay"
            )

            _, features_validation, _, target_validation = train_test_split(features, target, test_size = 0.33, random_state = 42)

            self.model.fit(
                features=features,
                target=target
            )
        features = self.model.preprocess(
            data=self.data
        )

        predicted_targets = self.model.predict(
            features=features
        )

        assert isinstance(predicted_targets, list)
        assert len(predicted_targets) == features.shape[0]
        assert all(isinstance(predicted_target, int) for predicted_target in predicted_targets)


    def test_save_model(self):

        features, target = self.model.preprocess(
            data=self.data,
            target_column="delay"
        )
        self.model.fit(features=features, target=target)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "model.pkl")
            save_model(self.model, model_path)

            assert os.path.exists(model_path)

    def test_load_model(self):
        features, target = self.model.preprocess(
            data=self.data,
            target_column="delay"
        )
        self.model.fit(features=features, target=target)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = os.path.join(tmp_dir, "model.pkl")
            save_model(self.model, model_path)

            loaded_model = load_model(model_path)

            assert isinstance(loaded_model, DelayModel)
            assert loaded_model._model is not None
            assert loaded_model._preprocessor is not None
            assert loaded_model.is_fitted is True

            features_loaded = loaded_model.preprocess(self.data)
            predictions = loaded_model.predict(features_loaded)

            assert isinstance(predictions, list)
            assert len(predictions) == features_loaded.shape[0]
