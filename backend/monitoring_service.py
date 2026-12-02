"""Single-device, bounded in-memory monitor. No database is required."""
from collections import deque
from datetime import datetime, timezone
from threading import RLock
from shared.feature_extraction import WINDOW_SECONDS, extract_features

class MonitoringService:
    def __init__(self, model):
        self.model = model
        self.lock = RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.buffer = []
            self.measurements = deque(maxlen=600)
            self.predictions = deque(maxlen=100)
            self.last_timestamp = None
            self.latest_prediction = None
            self.last_received_at = None
            self.gaps = 0

    def receive(self, row):
        with self.lock:
            t = row['timestamp']
            if self.last_timestamp is not None:
                if t <= self.last_timestamp:
                    raise ValueError('Timestamps must increase. Reset the monitor before replaying the CSV again.')
                if t != self.last_timestamp + 1:
                    # Never classify a window spanning omitted/invalid data or a demo segment gap.
                    self.buffer.clear()
                    self.latest_prediction = None
                    self.gaps += 1
            self.buffer.append(row)
            self.measurements.append(row)
            self.last_timestamp = t
            self.last_received_at = datetime.now(timezone.utc).isoformat()
            prediction = None
            if len(self.buffer) == WINDOW_SECONDS:
                window = self.buffer
                self.buffer = []
                prediction = self.model.predict(extract_features(window))
                prediction.update(window_start=window[0]['timestamp'], window_end=t,
                                  processed_at=datetime.now(timezone.utc).isoformat())
                self.latest_prediction = prediction
                self.predictions.append(prediction)
            return {'accepted': True, 'buffer_count': len(self.buffer), 'prediction': prediction}

    def status(self):
        with self.lock:
            return {'latest_measurement': self.measurements[-1] if self.measurements else None,
                    'latest_prediction': self.latest_prediction,
                    'buffer_count': len(self.buffer), 'window_seconds': WINDOW_SECONDS,
                    'gap_count': self.gaps, 'last_received_at': self.last_received_at}

    def history(self):
        with self.lock:
            return {'measurements': list(self.measurements), 'predictions': list(self.predictions)}
