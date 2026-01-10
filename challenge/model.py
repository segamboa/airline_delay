import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from challenge.label_transformer import transform_labels
import pickle

from typing import Tuple, Union, List

class DelayModel:

    def __init__(
        self
    ):
        self._model = None # Model should be saved in this attribute.
        self._preprocessor = None # Preprocessor should be saved in this attribute.
        self.is_fitted = False

    def preprocess(
        self,
        data: pd.DataFrame,
        target_column: str = None
    ) -> Union[Tuple[pd.DataFrame, pd.DataFrame], pd.DataFrame]:
        """
        Prepare raw data for training or predict.

        Args:
            data (pd.DataFrame): raw data.
            target_column (str, optional): if set, the target is returned.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: features and target.
            or
            pd.DataFrame: features.
        """

        if self._preprocessor is None:
            self._preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ["OPERA", "TIPOVUELO", "MES"],
                        
                    )
                ],
                remainder="drop",
                verbose_feature_names_out=False
            )
        if target_column is not None:
            y = transform_labels(data, target_column)
            if  self.is_fitted == False:
                X = self._preprocessor.fit_transform(data)
                self.is_fitted = True
                return pd.DataFrame(X, columns=self._preprocessor.get_feature_names_out()), y
        else:
            X = self._preprocessor.transform(data)
            return pd.DataFrame(X, columns=self._preprocessor.get_feature_names_out())


    def fit(
        self,
        features: pd.DataFrame,
        target: pd.DataFrame
    ) -> None:
        """
        Fit model with preprocessed data.

        Args:
            features (pd.DataFrame): preprocessed data.
            target (pd.DataFrame): target.
        """
        y = target.values.ravel()

        n_y0 = (y == 0).sum()
        n_y1 = (y == 1).sum()

        self._model = LogisticRegression(
            class_weight={
                1: n_y0 / len(y),
                0: n_y1 / len(y)
            }
        )

        self._model.fit(features, y)

    def predict(
        self,
        features: pd.DataFrame
    ) -> List[int]:
        """
        Predict delays for new flights.

        Args:
            features (pd.DataFrame): preprocessed data.
        
        Returns:
            (List[int]): predicted targets.
        """
        if self._model is None:
            raise Exception("Model is not fitted yet.")

        predictions = self._model.predict(features)
        return predictions.tolist()

def save_model(
    model: DelayModel,
    filepath: str
) -> None:
    """
    Save model to a file.

    Args:
        model (DelayModel): model to save.
        filepath (str): path to the file.
    """
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(
    filepath: str
) -> DelayModel:
    """
    Load model from a file.

    Args:
        filepath (str): path to the file.

    Returns:
        DelayModel: loaded model.
    """
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model