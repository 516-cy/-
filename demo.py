"""Synthetic gauge and decision routing. Requires no model or dataset."""
from station.measure import fixture
from station.fusion import route

def main():
    visual = dict(label="OK", confidence=.98, score=.02)
    normal = dict(label="normal", confidence=.95, score=.05)
    abnormal = dict(label="abnormal", confidence=.93, score=.93)
    for diameter, audio, expected in [
        (20, normal, "OK"), (20.2, normal, "NG"),
        (20, abnormal, "REVIEW"), (20, None, "REVIEW"),
    ]:
        result = route(visual, audio, fixture(diameter))
        print("synthetic", diameter, audio and audio["label"], result["label"])
        if result["label"] != expected:
            raise RuntimeError(result)

if __name__ == "__main__":
    main()
