"""Synthetic fixtures only. No fabricated data/model is included in runtime artifacts."""
import csv
import joblib
import pandas as pd
import pytest
import sklearn
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from backend.main import create_app
from shared.feature_extraction import CONTRACT_VERSION, FEATURE_NAMES, SIGNALS, WINDOW_SECONDS, extract_features
from simulator.simulator import replay


def measurement(t, val=1.):
    return {'timestamp': t, **{s: val for s in SIGNALS}}

@pytest.fixture
def model_path(tmp_path):
    # Tiny synthetic model for testing wiring, not a WESAD-trained classifier.
    x = pd.concat([extract_features([measurement(t, v) for t in range(30)]) for v in [1.,2.,8.,9.]], ignore_index=True)
    m = Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression())]).fit(x,[0,0,1,1])
    m.stress_contract_ = {'version': CONTRACT_VERSION,'window_seconds':WINDOW_SECONDS,'features':list(FEATURE_NAMES),'sklearn_version':sklearn.__version__}
    p = tmp_path/'test.joblib'; joblib.dump(m,p)
    return p


def test_full_window_fhir_and_reset(model_path):
    with TestClient(create_app(model_path)) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/fhir/latest').status_code == 404
        for t in range(30):
            r = client.post('/measurements',json=measurement(t))
            assert r.status_code == 200
            assert (r.json()['prediction'] is None) == (t < 29)
        assert client.get('/status').json()['latest_prediction']['classification'] == 'No Stress'
        assert client.get('/fhir/latest').json()['resourceType'] == 'Observation'
        assert len(client.get('/history').json()['predictions']) == 1
        assert client.post('/measurements',json=measurement(29)).status_code == 409
        assert client.post('/reset').status_code == 200
        assert client.get('/status').json()['latest_measurement'] is None


def test_gap_and_schema(model_path):
    with TestClient(create_app(model_path)) as client:
        assert client.post('/measurements',json={**measurement(0),'reference_label':'Stress'}).status_code == 422
        for t in range(15): client.post('/measurements',json=measurement(t)).raise_for_status()
        r = client.post('/measurements',json=measurement(50)).json()
        assert r['buffer_count'] == 1 and r['prediction'] is None
        assert client.get('/status').json()['gap_count'] == 1
        for t in range(51,80): client.post('/measurements',json=measurement(t)).raise_for_status()
        assert client.get('/status').json()['latest_prediction']['window_start'] == 50


def test_simulator_http_contract(model_path,tmp_path):
    csv_path = tmp_path/'test.csv'
    with csv_path.open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['timestamp',*SIGNALS,'reference_label']); w.writeheader()
        for t in range(60):
            w.writerow({**measurement(t,1. if t < 30 else 9.),'reference_label':'dummy reference never transmitted'})
    with TestClient(create_app(model_path)) as client:
        # TestClient exercises actual HTTP routes and validation in-process.
        assert replay(csv_path, 'http://testserver', interval=0, session=client) == 60
        assert [p['classification'] for p in client.get('/history').json()['predictions']] == ['No Stress','Stress']
