"""Streamlit client: display API data, never run the ML model."""
from datetime import datetime, timezone
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title='Physiological Stress Monitoring', layout='wide')
st.title('Physiological Stress Monitoring')
st.caption('WESAD | Simulated wearable | Educational prototype, not a clinical diagnosis')
api = st.sidebar.text_input('Backend URL', os.getenv('STRESS_API_URL', 'http://127.0.0.1:8000')).rstrip('/')
refresh = st.sidebar.checkbox('Auto-refresh every second', value=True)

def get(path):
    r = requests.get(f'{api}{path}', timeout=3)
    r.raise_for_status()
    return r.json()

@st.fragment(run_every=1 if refresh else None)
def monitor():
    try:
        status, history = get('/status'), get('/history')
    except (requests.RequestException, ValueError) as e:
        st.error(f'Backend unavailable: {e}')
        return
    latest = status['latest_measurement']
    if not latest:
        st.info('Waiting for wearable measurements. Start the simulator.')
        return
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(status['last_received_at'])).total_seconds()
    st.caption(f"Last received {max(0, age):.1f}s ago | source timestamp {latest['timestamp']}s | recording gaps {status['gap_count']}")
    if age > 5:
        st.warning('No recent measurements. Replay may have finished or stopped; the last prediction is historical.')
    cols = st.columns(4)
    cols[0].metric('EDA (uS)', f"{latest['eda']:.2f}")
    cols[1].metric('Skin temperature (C)', f"{latest['temperature']:.2f}")
    cols[2].metric('BVP variability (a.u.)', f"{latest['bvp_std']:.2f}")
    cols[3].metric('Acceleration magnitude (raw units)', f"{latest['acceleration']:.2f}")
    p = status['latest_prediction']
    if p:
        st.subheader(f"Latest prediction: {p['classification']}")
        st.caption(f"Source window {p['window_start']}–{p['window_end']} seconds")
        if p['probability'] is not None:
            st.write(f"Model-estimated probability: {p['probability']:.1%} (not clinically calibrated)")
    else:
        st.info('Waiting for a complete contiguous window before classification.')
    st.progress(status['buffer_count'] / status['window_seconds'], text=f"Next window: {status['buffer_count']}/{status['window_seconds']} seconds")
    df = pd.DataFrame(history['measurements']).set_index('timestamp')
    left, right = st.columns(2)
    for col, name, title in [(left,'eda','EDA (uS)'),(right,'temperature','Temperature (C)'),(left,'bvp_std','BVP variability (a.u.)'),(right,'acceleration','Acceleration magnitude (raw units)')]:
        with col:
            st.markdown(f'**{title}**')
            # Insert NaN at discontinuities so plots do not imply continuous acquisition.
            series = df[[name]].copy()
            gaps = series.index.to_series().diff().gt(1)
            if gaps.any():
                for t in series.index[gaps]:
                    series.loc[t-1] = float('nan')
            st.line_chart(series.sort_index(), height=180)
    st.subheader('Prediction history')
    if history['predictions']:
        st.dataframe(pd.DataFrame(history['predictions']).drop(columns=['label']), hide_index=True, use_container_width=True)
    else:
        st.caption('No completed windows yet.')
    if p:
        with st.expander('FHIR R4 Observation (example)'):
            try:
                st.json(get('/fhir/latest'))
            except requests.RequestException as exc:
                st.caption(f'Unavailable: {exc}')

if not refresh:
    st.button('Refresh now')
monitor()
