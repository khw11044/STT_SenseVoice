from .sensevoice_stt import SenseVoiceSTT
from .fasterwhisper_stt import FasterWhisperSTT


class STTFactory:
    @staticmethod
    def create_stt(stt_type: str, **kwargs):
        """
        STT 인스턴스 생성

        Args:
            stt_type (str): STT 타입
                - 'sensevoice': FunASR 기반 SenseVoice
                - 'faster-whisper': CTranslate2 기반 faster-whisper (권장!)
            
            **kwargs: STT 설정 파라미터
            
            sensevoice용:
                - device: 실행 디바이스 ("cuda:0", "cpu")
                - language: 인식 언어 ("auto", "ko", "en", "zh", "ja")
                - model_dir: 모델 경로
            
            faster-whisper용:
                - model_name: 모델 이름 ("tiny", "base", "small", "medium", "large-v3" 등)
                - device: "cuda", "cpu", "auto"
                - compute_type: "float16", "int8", "auto"
                - language: 인식 언어 ("ko", "en" 등, None이면 자동 감지)
                - beam_size: 빔 서치 크기 (1-5)
            

        Returns:
            BaseSTT: STT 인스턴스
        """
        stt_type = stt_type.lower().replace("_", "-")
        
        if stt_type == 'sensevoice':
            return SenseVoiceSTT(**kwargs)
        
        elif stt_type in ['faster-whisper', 'fasterwhisper', 'whisper']:
            return FasterWhisperSTT(**kwargs)
        
        else:
            raise ValueError(
                f'Unknown STT type: {stt_type}. '
                f'Available: {STTFactory.available_types()}'
            )
    
    @staticmethod
    def available_types() -> list:
        """사용 가능한 STT 타입 목록 반환"""
        types = ['sensevoice', 'faster-whisper']
        if HAS_WHISPER_ONNX:
            types.append('whisper-onnx')
        return types