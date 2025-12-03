import numpy as np
from collections import deque


class SpeechSegmentManager:
    def __init__(self,
                 sample_rate: int = 48000,
                 min_speech_duration_ms: int = 600,      # 최소 발화 길이
                 min_silence_duration_ms: int = 600,     # 발화 끝으로 간주할 침묵
                 pre_speech_padding_ms: int = 600,       # 발화 시작 전 버퍼
                 max_speech_duration_s: float = 30.0):   # 최대 발화 길이
        """
        발화 구간 관리자
        
        VAD 결과를 받아서 발화 시작/끝을 판단하고,
        완성된 발화 구간을 STT로 전달하기 위해 관리합니다.
        
        Args:
            sample_rate: 입력 오디오 샘플레이트 (Hz)
            min_speech_duration_ms: 발화로 인정할 최소 음성 길이 (ms)
            min_silence_duration_ms: 발화 종료로 판단할 침묵 길이 (ms)
            pre_speech_padding_ms: 발화 시작 전 포함할 버퍼 길이 (ms)
            max_speech_duration_s: 최대 발화 길이 (초), 초과 시 강제 분할
        """
        self.sample_rate = sample_rate
        self.min_speech_samples = int(sample_rate * min_speech_duration_ms / 1000)
        self.min_silence_samples = int(sample_rate * min_silence_duration_ms / 1000)
        self.pre_speech_samples = int(sample_rate * pre_speech_padding_ms / 1000)
        self.max_speech_samples = int(sample_rate * max_speech_duration_s)
        
        # 상태
        self.is_speaking = False
        self.speech_buffer = []           # 현재 발화 버퍼
        self.pre_speech_buffer = deque(maxlen=self.pre_speech_samples)  # 링버퍼
        self.pending_speech_buffer = []   # 발화 감지 대기 중 임시 버퍼
        self.silence_samples = 0          # 연속 침묵 샘플 수
        self.speech_samples = 0           # 연속 발화 샘플 수
        
        # 완성된 발화 세그먼트
        self.complete_segments = []
    
    def update(self, audio_chunk: np.ndarray, is_speech: bool):
        """
        새 오디오 청크와 VAD 결과를 받아 상태 업데이트
        
        Args:
            audio_chunk: 오디오 데이터 (numpy array)
            is_speech: VAD 감지 결과 (True: 음성, False: 비음성)
        """
        samples = audio_chunk.flatten()
        
        if not self.is_speaking:
            # 발화 중이 아닐 때
            if is_speech:
                self.speech_samples += len(samples)
                self.silence_samples = 0
                # 발화 감지 대기 중인 청크를 임시 버퍼에 저장
                self.pending_speech_buffer.extend(samples)
                
                # 최소 발화 길이 도달 시 발화 시작으로 판단
                if self.speech_samples >= self.min_speech_samples:
                    self.is_speaking = True
                    # pre-speech 버퍼 + 감지 대기 중 버퍼 모두 포함
                    self.speech_buffer = list(self.pre_speech_buffer)
                    self.speech_buffer.extend(self.pending_speech_buffer)
                    self.pending_speech_buffer = []  # 임시 버퍼 초기화
                    print("[VAD] 발화 시작 감지")
            else:
                # 비음성일 때는 pre_speech_buffer에만 추가
                self.pre_speech_buffer.extend(samples)
                # 임시 버퍼도 pre_speech_buffer로 이동 (발화가 아니었으므로)
                if self.pending_speech_buffer:
                    self.pre_speech_buffer.extend(self.pending_speech_buffer)
                    self.pending_speech_buffer = []
                self.speech_samples = 0
        
        else:
            # 발화 중일 때
            self.speech_buffer.extend(samples)
            
            if is_speech:
                self.silence_samples = 0
            else:
                self.silence_samples += len(samples)
                
                # 충분한 침묵이 감지되면 발화 종료
                if self.silence_samples >= self.min_silence_samples:
                    self._finalize_segment()
            
            # 최대 발화 길이 초과 시 강제 종료
            if len(self.speech_buffer) >= self.max_speech_samples:
                print("[VAD] 최대 발화 길이 도달, 강제 분할")
                self._finalize_segment()
    
    def _finalize_segment(self):
        """발화 구간을 완성하고 버퍼 초기화"""
        if len(self.speech_buffer) > 0:
            segment = np.array(self.speech_buffer, dtype=np.float32)
            self.complete_segments.append(segment)
            duration = len(segment) / self.sample_rate
            print(f"[VAD] 발화 종료 - 길이: {duration:.2f}초")
        
        # 상태 초기화
        self.is_speaking = False
        self.speech_buffer = []
        self.pending_speech_buffer = []
        self.silence_samples = 0
        self.speech_samples = 0
        self.pre_speech_buffer.clear()
    
    def has_complete_segment(self) -> bool:
        """완성된 발화 구간이 있는지 확인"""
        return len(self.complete_segments) > 0
    
    def get_segment(self) -> np.ndarray:
        """완성된 발화 구간 하나를 반환 (FIFO)"""
        if self.complete_segments:
            return self.complete_segments.pop(0)
        return None
    
    def reset(self):
        """모든 상태 초기화"""
        self.is_speaking = False
        self.speech_buffer = []
        self.pending_speech_buffer = []
        self.pre_speech_buffer.clear()
        self.silence_samples = 0
        self.speech_samples = 0
        self.complete_segments = []
        print("[VAD] SpeechSegmentManager reset")
    
    def get_status(self) -> dict:
        """현재 상태 정보 반환"""
        return {
            'is_speaking': self.is_speaking,
            'speech_buffer_samples': len(self.speech_buffer),
            'speech_buffer_duration': len(self.speech_buffer) / self.sample_rate if self.speech_buffer else 0,
            'pending_segments': len(self.complete_segments),
            'silence_samples': self.silence_samples,
            'speech_samples': self.speech_samples,
        }
