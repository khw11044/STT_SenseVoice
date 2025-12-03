from .webrtc_vad import WebRtcVAD
from .silero_vad import SileroVAD


class VADFactory:
    @staticmethod
    def create_vad(vad_type: str, node, **kwargs):
        """
        VAD 인스턴스 생성

        Args:
            vad_type (str): VAD 타입 ('webrtc', 'silero', 또는 'ixi')
            node (Node): ROS2 노드
            **kwargs: VAD 설정 파라미터

        Returns:
            BaseVAD: VAD 인스턴스
        """
        if vad_type.lower() == 'webrtc':
            return WebRtcVAD(node, **kwargs)
        elif vad_type.lower() == 'silero':
            return SileroVAD(node, **kwargs)
        else:
            raise ValueError(f'Unknown VAD type: {vad_type}')
