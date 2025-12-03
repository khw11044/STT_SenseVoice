from abc import ABC, abstractmethod
import logging
import numpy as np

# ROS2 import는 optional
try:
    from rclpy.node import Node
    HAS_ROS2 = True
except ImportError:
    Node = None
    HAS_ROS2 = False


class SimpleLogger:
    """ROS2 없이 사용할 간단한 로거"""
    def __init__(self, name="VAD"):
        self.logger = logging.getLogger(name)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('[%(name)s] %(message)s'))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def info(self, msg):
        self.logger.info(msg)
    
    def debug(self, msg):
        self.logger.debug(msg)
    
    def warn(self, msg):
        self.logger.warning(msg)
    
    def error(self, msg):
        self.logger.error(msg)


class BaseVAD(ABC):
    def __init__(self, node=None, sample_rate=48000, frame_duration=30):
        """
        VAD(Voice Activity Detection) 기본 클래스

        Args:
            node: ROS2 노드 (optional, None이면 standalone 모드)
            sample_rate (int): 샘플링 레이트 (Hz)
            frame_duration (int): 프레임 길이 (ms)
        """
        self.node = node
        self.sample_rate = sample_rate
        self.frame_duration = frame_duration
        self.samples_per_frame = int(sample_rate * frame_duration / 1000)
        self.frame_buffer = np.array([], dtype=np.int16)
        
        # 로거 설정
        if node is not None and hasattr(node, 'get_logger'):
            self._logger = node.get_logger()
        else:
            self._logger = SimpleLogger(self.__class__.__name__)

    def get_logger(self):
        """로거 반환"""
        return self._logger

    @abstractmethod
    def process_frame(self, new_frame):
        """
        새로운 오디오 프레임에 대한 VAD 처리

        Args:
            new_frame (numpy.ndarray): 입력 오디오 프레임

        Returns:
            tuple: (is_speech, processed_frame) 또는 None
        """
        pass

    def reset_buffer(self):
        """프레임 버퍼 초기화"""
        self.frame_buffer = np.array([], dtype=np.int16)
        self._logger.debug('VAD frame buffer reset')

    def get_frame_info(self):
        """현재 프레임 설정 정보 반환"""
        return {
            'sample_rate': self.sample_rate,
            'frame_duration': self.frame_duration,
            'samples_per_frame': self.samples_per_frame,
            'buffer_size': len(self.frame_buffer)
        }
