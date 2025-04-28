import queue
import re
import threading
import numpy as np
import sounddevice as sd
from sounddevice import CallbackFlags
from eou import predictor
from sence import SenceVoice, Paraformer
from vad import VAD
from numpy.typing import NDArray
from loguru import logger
from libs.easy_llm import *
from prompt.audio import ChatRoundEnd
from script.test_pyttsx3 import tts

model = gemma3_4b


class AsrService:
    PAUSE_TIME: float = 0.05  # 每次处理循环之间的等待时间（秒）
    SAMPLE_RATE: int = 16000  # 输入音频流的采样率（Hz）
    VAD_SIZE: int = 32  # 用于语音活动检测（VAD）的采样时长（毫秒）
    VAD_THRESHOLD: float = 0.5  # 触发语音检测的阈值
    BUFFER_SIZE: int = 800  # VAD 检测前的音频缓冲时长（毫秒）
    PAUSE_LIMIT: int = 640  # 在处理前允许的最大静默时长（毫秒）
    SIMILARITY_THRESHOLD: int = 2  # 唤醒词相似度的判断阈值

    def __init__(self, ):
        self._vad_model = VAD()
        self._asr_model = Paraformer()
        # 初始化示例队列和状态标志
        self._sample_queue: queue.Queue[tuple[NDArray[np.float32], bool]] = queue.Queue()
        self._buffer: queue.Queue[NDArray[np.float32]] = queue.Queue(maxsize=self.BUFFER_SIZE // self.VAD_SIZE)
        self._recording_started = False
        self.interruptible = False
        self.currently_speaking = threading.Event()
        self.shutdown_event = threading.Event()
        self._gap_counter = 0
        self.maybe_end = []
        self.temp_text = ''

        def audio_callback_for_sd_input_stream(
                indata: np.dtype[np.float32],
                frames: int,
                time: sd.CallbackStop,
                status: CallbackFlags,
        ) -> None:
            data = np.array(indata).copy().squeeze()  # Reduce to single channel if necessary
            vad_value = self._vad_model(np.expand_dims(data, 0))
            # print(data.shape, vad_value)
            vad_confidence = vad_value > self.VAD_THRESHOLD
            self._sample_queue.put((data, bool(vad_confidence)))

        self.input_stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            callback=audio_callback_for_sd_input_stream,
            blocksize=int(self.SAMPLE_RATE * self.VAD_SIZE / 1000),
        )  # 每秒有16000个采样，则除以1000，得到每毫秒有160个采样，再乘以32，得到每32毫秒有512个采样。
        # 每次从输入音频中取出 512 个采样点 = 32ms 的音频数据

    def start_listen_event_loop(self) -> None:
        self.input_stream.start()
        logger.success("Audio Modules Operational")
        logger.success("Listening...")
        # Loop forever, but is 'paused' when new samples are not available
        try:
            while True:
                sample, vad_confidence = self._sample_queue.get()
                self._handle_audio_sample(sample, vad_confidence)
        except KeyboardInterrupt:
            self.input_stream.stop()

    def _manage_pre_activation_buffer(self, sample: NDArray[np.float32], vad_confidence: bool) -> None:
        """
        一旦检测到人声活动，则将缓冲区内的sample（检测到人声之前的一小段音频 800ms），放置到self._samples中，并且设置self._recording_started为True
        """
        if self._buffer.full():
            self._buffer.get()  # 丢弃最旧的样本，为新样本腾出空间
        self._buffer.put(sample)

        if vad_confidence:  # 检测到语音活动
            # if not self.interruptible and self.currently_speaking.is_set():
            #     logger.info("当前禁用中断，且助手正在说话，忽略新的输入。")
            #     return

            sd.stop()  # 停止音频流，防止音频重叠
            self.processing = False  # 关闭 LLM 和 TTS 线程的处理！！！
            self._samples = list(self._buffer.queue)
            self._recording_started = True

    def _process_activated_audio(self, sample: NDArray[np.float32], vad_confidence: bool) -> None:
        # 将检测到人声之后的音频，放置到self._samples。
        self._samples.append(sample)

        if not vad_confidence:  # 当然这个新sample可能，没有检测到语音活动，此时还是会将其添加到self._samples，并且累加计数器。
            self._gap_counter += 1
            if self._gap_counter >= self.PAUSE_LIMIT // self.VAD_SIZE:  # 当计数器到达阈值（最大静默时间）时，判断为一段话说完了，触发音频处理
                self._process_detected_audio()
        else:
            self._gap_counter = 0

    def extract_integers(self, text: str) -> int:
        """
        从字符串中提取所有整数（支持正负数）

        参数:
            text (str): 输入的字符串

        返回:
            List[int]: 提取出的整数列表
        """
        integers = [int(n) for n in re.findall(r"-?\d+", text)]
        if integers:
            return integers[0]
        else:
            return 1

    def check_user_round_end_llm(self, text):
        if not self.temp_text:
            pre_text = text
        else:
            pre_text = self.temp_text
        message = MsgList(HumanMsg(content=ChatRoundEnd().format(text=pre_text)))
        llm_resp = ''
        for chunk in gemma3_4b.stream(message.to_json()):
            llm_resp += chunk
        speak_end = self.extract_integers(llm_resp)
        print(speak_end)
        if speak_end == 0:
            self.temp_text += text
        else:
            self.temp_text += text
            logger.info(f'检测到用户轮次结束：{self.temp_text}')
            self.temp_text = ''

    def check_user_round_end_bert(self, text):
        if not self.temp_text:
            pre_text = text
        else:
            pre_text = self.temp_text
        speak_end = predictor.predict(pre_text)[0]
        if speak_end >= 0.5:
            self.temp_text += text
            now_text = self.temp_text
            logger.info(f'检测到用户轮次结束：{now_text}')
            tts(text)
            self.temp_text = ''
            return now_text
        else:
            self.temp_text += text
            logger.info(f'置信度：{speak_end}，当前句子：{self.temp_text}')

    def call_llm(self, text):
        pass

    def _process_detected_audio(self) -> None:
        logger.debug("Detected pause after speech. Processing...")
        detected_text = self.asr(self._samples)
        if detected_text:
            logger.success(f"ASR text: '{detected_text}'")
            user_turns = self.check_user_round_end_bert(detected_text)
            if user_turns:
                self.call_llm(user_turns)

        self.reset()
        self.input_stream.start()

    def reset(self) -> None:
        logger.debug("Resetting recorder...")
        self._recording_started = False
        self._samples.clear()
        self._gap_counter = 0
        with self._buffer.mutex:
            self._buffer.queue.clear()

    def asr(self, samples: list[NDArray[np.float32]]) -> str:
        audio = np.concatenate(samples)
        audio = audio / np.max(np.abs(audio)) / 2
        detected_text = self._asr_model.transcribe(audio)
        return detected_text

    def _handle_audio_sample(self, sample: NDArray[np.float32], vad_confidence: bool) -> None:
        if not self._recording_started:
            self._manage_pre_activation_buffer(sample, vad_confidence)
        else:
            self._process_activated_audio(sample, vad_confidence)


if __name__ == '__main__':
    asr = AsrService()
    asr.start_listen_event_loop()

    # pip install torch==2.1.0+cu118 torchaudio==2.1.0+cu118 --index-url https://download.pytorch.org/whl/test/cu118
