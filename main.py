#!/usr/bin/env python3
"""
실시간 VAD + SenseVoice STT 파이프라인
ROS2 없이 단독 실행 가능한 테스트 버전
"""

import numpy as np
import sounddevice as sd
import threading
import queue
import time
from scipy import signal

# 로컬 모듈
from processors.vad import VADFactory
from processors.stt import STTFactory
from utils.speech_segment import SpeechSegmentManager


# ============================================
# 메인 파이프라인
# ============================================
class RealtimeSTTPipeline:
    def __init__(self,
                 sample_rate=48000,
                 chunk_duration_ms=30,
                 device="cpu",
                 language="ko",
                 vad_type="silero",
                 vad_threshold=0.5):
        """
        실시간 VAD + STT 파이프라인
        
        Args:
            sample_rate: 마이크 샘플레이트 (Hz)
            chunk_duration_ms: 오디오 청크 길이 (ms)
            device: STT 디바이스 ("cuda:0" 또는 "cpu")
            language: 인식 언어 ("ko", "en", "zh", "ja", "auto")
            vad_type: VAD 타입 ("silero" 또는 "webrtc")
            vad_threshold: VAD 감지 임계값 (silero용)
        """
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000)
        
        # 컴포넌트 초기화
        print("=" * 50)
        print("Initializing components...")
        print("=" * 50)
        
        # VAD (Factory 사용)
        if vad_type == 'silero':
            self.vad = VADFactory.create_vad(
                vad_type='silero',
                node=None,  # standalone 모드
                sample_rate=sample_rate,
                threshold=vad_threshold
            )
        else:
            self.vad = VADFactory.create_vad(
                vad_type='webrtc',
                node=None,
                sample_rate=sample_rate,
                vad_mode=3
            )
        
        # Speech Segment Manager
        self.segment_manager = SpeechSegmentManager(
            sample_rate=sample_rate,
            min_speech_duration_ms=300,
            min_silence_duration_ms=600,
            pre_speech_padding_ms=200,
            max_speech_duration_s=30.0
        )
        
        # STT (Factory 사용)
        # self.stt = STTFactory.create_stt(
        #     stt_type='faster-whisper',  # 또는 'whisper', 'fasterwhisper'
        #     model_name='base',          # tiny, base, small, medium, large-v3 등
        #     device='cpu',              # cuda, cpu, auto
        #     compute_type='int8',        # float16, int8, auto
        #     language='ko',              # ko, en, zh, ja 등
        #     beam_size=5                 # 1-5 (작을수록 빠름)
        # )
        
        self.stt = STTFactory.create_stt(
            stt_type='sensevoice',
            device=device,
            language=language
        )
        
        
        # 오디오 큐
        self.audio_queue = queue.Queue()
        self.running = False
        
        print("=" * 50)
        print("All components ready!")
        print(f"  - VAD type: {vad_type}")
        print(f"  - Sample rate: {sample_rate} Hz")
        print(f"  - Chunk size: {self.chunk_size} samples ({chunk_duration_ms} ms)")
        print(f"  - STT device: {device}")
        print(f"  - Language: {language}")
        print("=" * 50)
    
    def audio_callback(self, indata, frames, time_info, status):
        """sounddevice 콜백"""
        if status:
            print(f"Audio status: {status}")
        self.audio_queue.put(indata.copy())
    
    def process_loop(self):
        """메인 처리 루프"""
        while self.running:
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            # VAD 처리
            result = self.vad.process_frame(audio_chunk)
            if result is None:
                continue
            
            # SileroVAD는 (is_speech, smoothed_prob, raw_prob) 반환
            # WebRtcVAD는 (is_speech, frame) 반환
            is_speech = result[0]
            
            # 발화 구간 관리
            self.segment_manager.update(audio_chunk, is_speech)
            
            # 완성된 발화가 있으면 STT 실행
            if self.segment_manager.has_complete_segment():
                segment = self.segment_manager.get_segment()
                
                # 16kHz로 리샘플링 (SenseVoice용)
                resampled = signal.resample(
                    segment, 
                    int(len(segment) * 16000 / self.sample_rate)
                ).astype(np.float32)
                
                # STT 실행
                print("\n[STT] 인식 중...")
                start = time.time()
                text = self.stt.transcribe(resampled, sample_rate=16000)
                elapsed = time.time() - start
                
                print(f"[STT] 결과: {text}")
                print(f"[STT] 처리 시간: {elapsed:.2f}초")
                print("-" * 40)
    
    def run(self):
        """파이프라인 실행"""
        self.running = True
        
        # 처리 스레드 시작
        process_thread = threading.Thread(target=self.process_loop, daemon=True)
        process_thread.start()
        
        print("\n🎤 마이크 입력 시작... (Ctrl+C로 종료)")
        print("-" * 40)
        
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                blocksize=self.chunk_size,
                callback=self.audio_callback
            ):
                while True:
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\n종료 중...")
        
        finally:
            self.running = False
            process_thread.join(timeout=2.0)
            print("종료 완료!")


# ============================================
# 실행
# ============================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Realtime VAD + SenseVoice STT")
    parser.add_argument("--device", default="cuda:0", 
                        help="STT 디바이스 (cuda:0 또는 cpu)")
    parser.add_argument("--language", default="ko", 
                        help="인식 언어 (ko, en, zh, ja, auto)")
    parser.add_argument("--sample-rate", type=int, default=48000,
                        help="마이크 샘플레이트 (Hz)")
    parser.add_argument("--vad-type", default="silero", choices=["silero", "webrtc"],
                        help="VAD 타입 (silero 또는 webrtc)")
    parser.add_argument("--vad-threshold", type=float, default=0.5,
                        help="VAD 감지 임계값 (0.0-1.0, silero용)")
    parser.add_argument("--chunk-ms", type=int, default=30,
                        help="오디오 청크 길이 (ms)")
    args = parser.parse_args()
    
    pipeline = RealtimeSTTPipeline(
        sample_rate=args.sample_rate,
        chunk_duration_ms=args.chunk_ms,
        device=args.device,
        language=args.language,
        vad_type=args.vad_type,
        vad_threshold=args.vad_threshold
    )
    pipeline.run()
