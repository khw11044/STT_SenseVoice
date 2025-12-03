from abc import ABC, abstractmethod
import numpy as np


class BaseSTT(ABC):
    def __init__(self, sample_rate: int = 16000, language: str = "auto"):
        """
        STT(Speech-to-Text) 기본 클래스
        
        Args:
            sample_rate (int): 입력 오디오 샘플링 레이트 (Hz)
            language (str): 인식 언어 ("auto", "ko", "en", "zh", "ja", "yue")
        """
        self.sample_rate = sample_rate
        self.language = language
    
    @abstractmethod
    def transcribe(self, audio_data: np.ndarray, sample_rate: int = None) -> str:
        """
        오디오 데이터를 텍스트로 변환
        
        Args:
            audio_data (np.ndarray): 입력 오디오 데이터
            sample_rate (int): 오디오 샘플레이트 (None이면 self.sample_rate 사용)
        
        Returns:
            str: 인식된 텍스트
        """
        pass
    
    @abstractmethod
    def transcribe_file(self, file_path: str) -> str:
        """
        오디오 파일을 텍스트로 변환
        
        Args:
            file_path (str): 오디오 파일 경로
        
        Returns:
            str: 인식된 텍스트
        """
        pass
    
    def get_info(self) -> dict:
        """현재 STT 설정 정보 반환"""
        return {
            'sample_rate': self.sample_rate,
            'language': self.language,
            'model_name': self.__class__.__name__
        }
