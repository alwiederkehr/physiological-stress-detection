"""Minimal FHIR R4 Observation example with a local, non-diagnostic code."""

def observation(prediction):
    return {
        'resourceType': 'Observation',
        'status': 'final',
        'code': {'text': 'Experimental WESAD physiological stress classification'},
        'subject': {'display': 'Simulated wearable participant'},
        'effectiveDateTime': prediction['processed_at'],
        'valueCodeableConcept': {'text': prediction['classification']},
        'method': {'text': 'Machine learning inference on replayed wrist-sensor data'},
        'note': [{'text': 'Educational prototype; not a clinical diagnosis. Effective time is simulation processing time, not original recording time.'}]
    }
