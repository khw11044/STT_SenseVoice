


## 사용법

```
# Silero VAD 사용 (기본)
python main.py --device cuda:0 --language ko --vad-type silero

# WebRTC VAD 사용
python main.py --device cuda:0 --language ko --vad-type webrtc

# CPU만 사용
python main.py --device cpu --language ko
```