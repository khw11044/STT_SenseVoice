import os
import numpy as np
from .base_stt import BaseSTT

try:
    from faster_whisper import WhisperModel
    HAS_FASTER_WHISPER = True
except ImportError:
    HAS_FASTER_WHISPER = False
    print("Warning: faster-whisper not installed. Run: pip install faster-whisper")


class FasterWhisperSTT(BaseSTT):
    """
    faster-whisper 기반 STT 구현 (CTranslate2)
    
    OpenAI Whisper 대비:
    - 4배 빠른 속도
    - 더 적은 메모리 사용
    - INT8 양자화 지원
    
    지원 모델:
    - tiny, tiny.en
    - base, base.en  
    - small, small.en
    - medium, medium.en
    - large-v1, large-v2, large-v3
    - distil-large-v2, distil-large-v3, distil-medium.en, distil-small.en
    - turbo
    """
    
    # 사용 가능한 모델 목록
    AVAILABLE_MODELS = [
        "tiny", "tiny.en",
        "base", "base.en",
        "small", "small.en",
        "medium", "medium.en",
        "large-v1", "large-v2", "large-v3",
        "distil-large-v2", "distil-large-v3",
        "distil-medium.en", "distil-small.en",
        "turbo"
    ]
    
    # compute_type 옵션
    COMPUTE_TYPES = {
        "cuda": ["float16", "int8_float16", "int8"],
        "cpu": ["int8", "float32"]
    }
    
    def __init__(self,
                 model_name: str = "base",
                 device: str = "auto",
                 compute_type: str = "auto",
                 language: str = "ko",
                 cpu_threads: int = 4,
                 num_workers: int = 1,
                 beam_size: int = 5):
        """
        faster-whisper STT 초기화
        
        Args:
            model_name: 모델 이름 (tiny, base, small, medium, large-v3 등)
            device: "cuda", "cpu", 또는 "auto"
            compute_type: 연산 타입
                - cuda: "float16" (기본), "int8_float16", "int8"
                - cpu: "int8" (기본), "float32"
                - "auto": 자동 선택
            language: 인식 언어 ("ko", "en", "zh", "ja" 등, None이면 자동 감지)
            cpu_threads: CPU 스레드 수 (CPU 사용 시)
            num_workers: 병렬 워커 수 (GPU 사용 시)
            beam_size: 빔 서치 크기 (1-5, 작을수록 빠름)
        """
        super().__init__(sample_rate=16000, language=language)
        
        if not HAS_FASTER_WHISPER:
            raise ImportError("faster-whisper is required. Install with: pip install faster-whisper")
        
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.num_workers = num_workers
        self.beam_size = beam_size
        
        # 모델 로드
        self._load_model()
    
    def _load_model(self):
        """faster-whisper 모델 로드"""
        print(f"[FasterWhisperSTT] Loading model: {self.model_name}")
        print(f"  - Device: {self.device}")
        print(f"  - Compute type: {self.compute_type}")
        print(f"  - Language: {self.language}")
        
        # 디바이스 자동 선택
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"  - Auto-detected device: {self.device}")
        
        # compute_type 자동 선택
        if self.compute_type == "auto":
            if self.device == "cuda":
                self.compute_type = "float16"
            else:
                self.compute_type = "int8"
            print(f"  - Auto-selected compute_type: {self.compute_type}")
        
        # 모델 로드 옵션
        load_kwargs = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        
        if self.device == "cpu":
            load_kwargs["cpu_threads"] = self.cpu_threads
        else:
            load_kwargs["num_workers"] = self.num_workers
        
        self.model = WhisperModel(self.model_name, **load_kwargs)
        
        print(f"[FasterWhisperSTT] Model loaded successfully!")
    
    def transcribe(self, audio_data: np.ndarray, sample_rate: int = None) -> str:
        """
        오디오 데이터를 텍스트로 변환
        
        Args:
            audio_data: numpy array (float32, -1~1 범위)
            sample_rate: 샘플레이트 (16000이 아니면 리샘플링 필요)
        
        Returns:
            인식된 텍스트
        """
        # float32로 변환
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # 정규화 (-1 ~ 1)
        if np.max(np.abs(audio_data)) > 1.0:
            audio_data = audio_data / 32768.0
        
        # 1D로 변환
        audio_data = audio_data.flatten()
        
        # transcribe 옵션
        transcribe_kwargs = {
            "beam_size": self.beam_size,
            "vad_filter": False,  # 외부 VAD 사용 중이므로 비활성화
            "without_timestamps": True,  # 타임스탬프 불필요
        }
        
        # 언어 설정 (None이면 자동 감지)
        if self.language and self.language != "auto":
            transcribe_kwargs["language"] = self.language
        
        # 추론
        segments, info = self.model.transcribe(audio_data, **transcribe_kwargs)
        
        # 결과 텍스트 결합
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())
        
        result = " ".join(text_parts)
        return result
    
    def transcribe_file(self, file_path: str) -> str:
        """
        오디오 파일을 텍스트로 변환
        
        Args:
            file_path: 오디오 파일 경로 (WAV, MP3 등 - PyAV로 디코딩)
        
        Returns:
            인식된 텍스트
        """
        # transcribe 옵션
        transcribe_kwargs = {
            "beam_size": self.beam_size,
            "vad_filter": True,  # 파일 처리 시 VAD 활성화
        }
        
        if self.language and self.language != "auto":
            transcribe_kwargs["language"] = self.language
        
        segments, info = self.model.transcribe(file_path, **transcribe_kwargs)
        
        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())
        
        result = " ".join(text_parts)
        return result
    
    def get_info(self) -> dict:
        """STT 설정 정보 반환"""
        info = super().get_info()
        info.update({
            'model_name': self.model_name,
            'device': self.device,
            'compute_type': self.compute_type,
            'cpu_threads': self.cpu_threads,
            'num_workers': self.num_workers,
            'beam_size': self.beam_size,
        })
        return info


# 사용 예시
if __name__ == "__main__":
    # GPU 사용 (float16)
    # stt = FasterWhisperSTT(
    #     model_name="base",
    #     device="cuda",
    #     compute_type="float16",
    #     language="ko"
    # )
    
    # CPU 사용 (int8 양자화)
    stt = FasterWhisperSTT(
        model_name="base",
        device="cpu",
        compute_type="int8",
        language="ko",
        cpu_threads=4
    )
    
    print(stt.get_info())
    
    # 테스트
    # result = stt.transcribe_file("test.wav")
    # print(result)