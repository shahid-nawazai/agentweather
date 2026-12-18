from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler


class _LSTMNetwork(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, sequence):
        result, _ = self.lstm(sequence)
        return self.output(result[:, -1, :]).squeeze(-1)


class SARIMAXRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, source_column: str) -> None:
        self.source_column = source_column
        self.imputer = SimpleImputer(strategy="median")
        self.result: Any = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SARIMAXRegressor":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        exog = self.imputer.fit_transform(X[[self.source_column]])
        self.result = SARIMAX(
            np.asarray(y, dtype=float),
            exog=exog,
            order=(1, 0, 0),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=50)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.result is None:
            raise RuntimeError("SARIMAX model has not been fitted.")
        exog = self.imputer.transform(X[[self.source_column]])
        forecast = self.result.get_forecast(steps=len(X), exog=exog)
        return np.asarray(forecast.predicted_mean, dtype=float)


class LSTMRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        sequence_length: int = 24,
        hidden_size: int = 16,
        epochs: int = 12,
    ) -> None:
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.network: Any = None
        self.feature_count = 0

    def _transform(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        values = np.asarray(X, dtype=np.float32)
        if fit:
            values = self.imputer.fit_transform(values)
            values = self.scaler.fit_transform(values)
        else:
            values = self.imputer.transform(values)
            values = self.scaler.transform(values)
        return np.asarray(values, dtype=np.float32)

    def _windows(self, values: np.ndarray) -> np.ndarray:
        windows = []
        for end in range(len(values)):
            start = max(0, end - self.sequence_length + 1)
            window = values[start : end + 1]
            if len(window) < self.sequence_length:
                padding = np.repeat(window[:1], self.sequence_length - len(window), axis=0)
                window = np.concatenate((padding, window), axis=0)
            windows.append(window)
        return np.asarray(windows, dtype=np.float32)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LSTMRegressor":
        import torch
        torch.manual_seed(42)
        torch.set_num_threads(1)
        values = self._transform(X, fit=True)
        self.feature_count = values.shape[1]
        self.sequence_length = min(self.sequence_length, len(values))
        windows = self._windows(values)
        features = torch.tensor(windows, dtype=torch.float32)
        labels = torch.tensor(np.asarray(y, dtype=np.float32))
        self.network = _LSTMNetwork(self.feature_count, self.hidden_size)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=0.01)
        loss_function = nn.MSELoss()

        self.network.train()
        for _ in range(self.epochs):
            permutation = torch.randperm(len(features))
            for start in range(0, len(features), 64):
                indexes = permutation[start : start + 64]
                optimizer.zero_grad()
                loss = loss_function(self.network(features[indexes]), labels[indexes])
                loss.backward()
                optimizer.step()
        return self

    def predict_with_context(
        self,
        history: pd.DataFrame,
        X: pd.DataFrame,
    ) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("LSTM model has not been fitted.")
        history_values = self._transform(history) if not history.empty else np.empty((0, self.feature_count))
        current_values = self._transform(X)
        values = np.concatenate((history_values, current_values), axis=0)
        windows = self._windows(values)[len(history_values) :]

        self.network.eval()
        with torch.no_grad():
            return self.network(torch.tensor(windows, dtype=torch.float32)).numpy().astype(float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_with_context(pd.DataFrame(columns=X.columns), X)

    def predict_window(self, X: pd.DataFrame) -> np.ndarray:
        if len(X) < self.sequence_length:
            raise ValueError(
                f"LSTM inference needs {self.sequence_length} feature rows; received {len(X)}."
            )
        return self.predict_with_context(
            pd.DataFrame(columns=X.columns),
            X.tail(self.sequence_length),
        )[-1:]
