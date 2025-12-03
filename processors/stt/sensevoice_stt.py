import numpy as np
from .base_stt import BaseSTT

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess


class SenseVoiceSTT(BaseSTT):
    def __init__(self,
                 model_dir: str = "FunAudioLLM/SenseVoiceSmall",    # iic/SenseVoiceSmall   # FunAudioLLM/SenseVoiceSmall
                 device: str = "cuda:0",
                 language: str = "auto"):
        """
        SenseVoice STT 구현
        
        Args:
            model_dir: 모델 경로 또는 HuggingFace/ModelScope 모델 ID
            device: 실행 디바이스 ("cuda:0" 또는 "cpu")
            language: 인식 언어 ("auto", "ko", "en", "zh", "ja", "yue")
        """
        super().__init__(sample_rate=16000, language=language)
        
        self.device = device
        self.model_dir = model_dir
        
        print(f"Loading SenseVoice model on {device}...")
        
        self.model = AutoModel(
            model=model_dir,
            trust_remote_code=True,
            device=device,     # device,
            hub="hf",  # HuggingFace에서 다운로드
        )
        
        # self.model = AutoModel(
        #     model=model_dir,
        #     vad_model="fsmn-vad",
        #     vad_kwargs={"max_single_segment_time": 30000},
        #     device="cuda:0",
        #     hub="hf",
        # )
        
        print("SenseVoice model loaded!")
    
    def transcribe(self, audio_data: np.ndarray, sample_rate: int = None) -> str:
        """
        오디오 데이터를 텍스트로 변환
        
        Args:
            audio_data: numpy array (float32 권장)
            sample_rate: 입력 오디오 샘플레이트 (현재 미사용, 16kHz 가정)
        
        Returns:
            인식된 텍스트
        """
        # float32로 변환
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        
        # int16 범위였다면 정규화 (-1 ~ 1)
        if np.max(np.abs(audio_data)) > 1.0:
            audio_data = audio_data / 32768.0
        
        res = self.model.generate(
            input=audio_data,
            cache={},
            language=self.language,
            use_itn=True,
            # batch_size=1,
        )
        
        if res and len(res) > 0:
            text = rich_transcription_postprocess(res[0]["text"])
            return text
        return ""
    
    def transcribe_file(self, file_path: str) -> str:
        """
        오디오 파일을 텍스트로 변환
        
        Args:
            file_path: 오디오 파일 경로
        
        Returns:
            인식된 텍스트
        """
        res = self.model.generate(
            input=file_path,
            cache={},
            language=self.language,
            use_itn=True,
            batch_size=1,
        )
        
        if res and len(res) > 0:
            text = rich_transcription_postprocess(res[0]["text"])
            return text
        return ""
    
    def get_info(self) -> dict:
        """STT 설정 정보 반환"""
        info = super().get_info()
        info.update({
            'model_dir': self.model_dir,
            'device': self.device,
        })
        return info
