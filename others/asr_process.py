"""
语音转文本
功能:
  - 从麦克风录音 (16kHz 单声道)
  - 调用本地 Paraformer 模型识别中文语音
  - 输出识别文本
  做一个简单的测试
"""

import sounddevice as sd
import numpy as np
import tempfile
import soundfile as sf
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from configs import config


SAMPLE_RATE = 16000       # 采样率（模型要求）
CHANNELS = 1              # 单声道
RECORD_SECONDS = 5        # 每次录音时长（秒）
MODEL_DIR = str(config.PRE_TRAINTED_DIR / 'paraformer')

PROMPT = (
    "本次语音识别为药厂机器人指令识别，可能的命令词包括："
    "一板西林瓶, 西林瓶, 包装袋, 小盒, 大箱, 说明书, "
    "搬箱子, 上料, 灭菌上瓶, 抽样检测, 拆零分拣, 停, 前进, 后退"
)

asr_pipeline = pipeline(
    task=Tasks.auto_speech_recognition,
    model=MODEL_DIR,
    device=config.DEVICE
)

def record_audio(duration=RECORD_SECONDS):
    """从麦克风录音并返回 numpy.float32 音频"""
    print(f"开始录音 {duration} 秒 ...")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype='float32'
    )
    sd.wait()
    return np.squeeze(audio)


def recognize_speech(audio_data, prompt=PROMPT):
    """
    将录制的语音数据输入模型，返回识别文本
    使用 prompt 提示模型优先识别药厂命令词
    并做简单字典纠错
    """
    # 将 numpy 数据保存为临时 WAV 文件（modelscope 接口要求文件路径输入）
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_data, SAMPLE_RATE)
        result = asr_pipeline(input=tmp.name, prompt=prompt)

    text = result[0]["text"]

    correction_dict = {
        "一把西零行": "一板西林瓶",
        "搬象子": "搬箱子",
        "西零瓶": "西林瓶",
    }
    for wrong, right in correction_dict.items():
        text = text.replace(wrong, right)

    return text


if __name__ == "__main__":
    print("\n=== 开始语音识别 ===")
    audio = record_audio(RECORD_SECONDS)
    print("正在识别中 ...")
    text = recognize_speech(audio)
    print("识别结果：", text)