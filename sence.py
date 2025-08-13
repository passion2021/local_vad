import os.path

from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from settings import BASE_DIR
import os

model_dir = os.path.join(BASE_DIR, "models", "SenseVoiceSmall")


class SenceVoice:
    def __init__(self):
        self.model = AutoModel(
            model=model_dir,
            trust_remote_code=True,
            remote_code="./model.py",
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="cuda:0",
        )

    def transcribe(self, audio) -> str:
        res = self.model.generate(
            input=audio,
            cache={},
            language="auto",  # "zn", "en", "yue", "ja", "ko", "nospeech"
            use_itn=True,
            batch_size_s=60,
            merge_vad=True,  #
            merge_length_s=15,
        )
        text = rich_transcription_postprocess(res[0]["text"])
        return text


class Paraformer:
    def __init__(self):
        self.model = AutoModel(model="paraformer-zh", punc_model="ct-punc", vad_model="fsmn-vad")

    def transcribe(self, audio) -> str:
        res = self.model.generate(input=audio,
                                  batch_size_s=300, )

        return res[0]["text"]
