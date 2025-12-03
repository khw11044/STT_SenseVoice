import numpy as np
import webrtcvad
from .base_vad import BaseVAD


class WebRtcVAD(BaseVAD):
    def __init__(self, node=None, sample_rate=48000, frame_duration=30, vad_mode=3):
        """
        WebRTC VAD 구현 클래스

        Args:
            node: ROS2 노드 (optional, None이면 standalone 모드)
            sample_rate (int): 샘플링 레이트 (Hz)
            frame_duration (int): 프레임 길이 (ms)
            vad_mode (int): WebRTC VAD 감도 레벨 (0-3)
        """
        super().__init__(node, sample_rate, frame_duration)

        try:
            self.vad = webrtcvad.Vad()
            self.vad.set_mode(vad_mode)
            self.get_logger().info(
                f'WebRTC VAD initialized:\n'
                f'Mode: {vad_mode}\n'
                f'Sample rate: {sample_rate} Hz\n'
                f'Frame duration: {frame_duration} ms'
            )
        except Exception as e:
            self.get_logger().error(f'Error initializing WebRTC VAD: {str(e)}')
            raise

    def process_frame(self, new_frame):
        try:
            self.frame_buffer = np.append(self.frame_buffer, new_frame.flatten())

            if len(self.frame_buffer) >= self.samples_per_frame:
                frame = self.frame_buffer[:self.samples_per_frame]
                self.frame_buffer = self.frame_buffer[self.samples_per_frame:]
                frame = np.ascontiguousarray(frame)

                is_speech = self.vad.is_speech(
                    frame.tobytes(),
                    self.sample_rate
                )

                if is_speech:
                    self.get_logger().debug(
                        f'WebRTC VAD detected speech in frame (size: {len(frame)})'
                    )

                return is_speech, frame

        except Exception as e:
            self.get_logger().error(f'Error in WebRTC VAD processing: {str(e)}')
            self.get_logger().debug(
                f'Frame details - size: {len(new_frame)}, '
                f'buffer size: {len(self.frame_buffer)}'
            )

        return None
