"""
callbacks.py
============
Custom Keras callbacks used during SGAN training.
"""

import time
from tensorflow.keras.callbacks import Callback


class TimingCallback(Callback):
    """
    Records wall-clock time for each epoch and the total training duration.

    Attributes:
        epoch_times : list of per-epoch wall-clock seconds.
        total_time  : total training wall time in seconds.
    """

    def on_train_begin(self, logs=None):
        self.epoch_times  = []
        self._train_start = time.perf_counter()

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_times.append(time.perf_counter() - self._epoch_start)

    def on_train_end(self, logs=None):
        self.total_time = time.perf_counter() - self._train_start
