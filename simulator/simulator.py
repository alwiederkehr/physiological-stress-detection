"""Replay one-second WESAD summaries over HTTP, without sending the labels."""
import argparse
import csv
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('bvp_mean', 'bvp_std', 'eda', 'temperature', 'acceleration')

def replay(path, api, interval=0.2, reset=True, session=None):
    if interval < 0:
        raise ValueError('Interval must be non-negative')
    http = session or requests.Session()
    api = api.rstrip('/')
    if reset:
        http.post(f'{api}/reset', timeout=10).raise_for_status()
    count = 0
    previous = None
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if not set(('timestamp', *FIELDS)).issubset(reader.fieldnames or []):
            raise ValueError('Invalid demo CSV: missing required columns')
        for row in reader:
            payload = {'timestamp': int(row['timestamp']), **{key: float(row[key]) for key in FIELDS}}
            t = payload['timestamp']
            if previous is not None and t <= previous:
                raise ValueError('CSV timestamps must increase')
            if previous is not None and t != previous + 1:
                print(f'--- Recording gap ({t-previous-1} skipped source seconds); resetting incomplete window ---')
            response = http.post(f'{api}/measurements', json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
            count += 1
            if result.get('prediction'):
                p = result['prediction']
                print(f"t={t}s | {p['classification']} | reference (not sent): {row.get('reference_label', 'N/A')}", flush=True)
            elif count % 10 == 0:
                print(f"t={t}s | buffer {result['buffer_count']}/30", flush=True)
            previous = t
            # Replay speed affects wall-clock time, never recorded timestamps/window size.
            if interval:
                time.sleep(interval)
    print(f'Finished: {count} measurements.', flush=True)
    return count

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=ROOT / 'data/demo_stream.csv')
    parser.add_argument('--api', default='http://127.0.0.1:8000')
    parser.add_argument('--interval', type=float, default=0.2, help='Wall-clock seconds per recorded second (1.0 = normal replay)')
    parser.add_argument('--no-reset', action='store_true')
    args = parser.parse_args()
    try:
        replay(args.csv, args.api, args.interval, not args.no_reset)
    except (OSError, ValueError, requests.RequestException) as exc:
        parser.exit(1, f'Simulator error: {exc}\n')

if __name__ == '__main__':
    main()
