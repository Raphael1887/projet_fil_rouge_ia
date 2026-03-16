"""Modeles DL. TODO: Completez LSTM et CNN1D."""
import time
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from src.config import SEQUENCE_LENGTH, RANDOM_SEED
from src.models.factory import register_model

@register_model("lstm")
def build_lstm(n_features=14, seq_len=SEQUENCE_LENGTH, **kw):
    """TODO: LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(16,relu) -> Dense(1). Compile mse."""
    model = models.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

@register_model("cnn1d")
def build_cnn1d(n_features=14, seq_len=SEQUENCE_LENGTH, **kw):
    """TODO: Conv1D(64,3) -> BN -> Pool -> Conv1D(32,3) -> BN -> GAP -> Dense(32,relu) -> Dense(1)."""
    model = models.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.Conv1D(64, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 3, activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

class MaxTimeCallback(callbacks.Callback):
    def __init__(self, max_minutes=15):
        super().__init__()
        self.max_seconds = max_minutes * 60
        self.start_time = None
    
    def on_train_begin(self, logs=None):
        self.start_time = time.time()
        
    def on_epoch_end(self, epoch, logs=None):
        if time.time() - self.start_time > self.max_seconds:
            self.model.stop_training = True
            print(f"\nArret : Limite de temps ({self.max_seconds/60} min) atteinte.")

def get_dl_callbacks(patience=5, max_minutes=15):
    """TODO: EarlyStopping, ReduceLROnPlateau, MaxTimeCallback."""
    return [
        callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1),
        MaxTimeCallback(max_minutes=max_minutes)
    ]
