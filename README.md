这是一个利用`whisper`模型生成视频字幕的脚本。

这个脚本提供了：
- ✅ GPU加速支持
- ✅ 批量处理功能  
- ✅ 多种输出格式（SRT、TXT、JSON）
- ✅ 命令行接口
- ✅ 错误处理和进度显示
- ✅ 内存优化

运行前请确保有足够的GPU内存（large模型需要约10GB显存）。如果显存不足，可以改用medium模型。

## 1. 环境准备和安装包

### 下载ffmpeg和CUDA

### 创建环境并安装依赖
```bash
# 创建conda环境（推荐）
conda create -n whisper-gpu python=3.9
conda activate whisper-gpu

# 安装PyTorch（根据CUDA版本选择）
# 这里选择CUDA版本为12.8
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128

# 或者CPU版本（如果没有GPU）
# pip install torch torchvision torchaudio

# 安装其他依赖
pip install openai-whisper
pip install moviepy==1.0.3
pip install ffmpeg-python
pip install tqdm
pip install pandas
pip install click
```

## 系统要求检查脚本

```python
# check_system.py
import torch
import whisper
import subprocess
import sys

def check_system():
    print("=" * 50)
    print("系统环境检查")
    print("=" * 50)
    
    # 检查Python版本
    print(f"Python版本: {sys.version}")
    
    # 检查PyTorch和CUDA
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 检查FFmpeg
    try:
        ffmpeg_version = subprocess.check_output(["ffmpeg", "-version"]).decode().split('\n')[0]
        print(f"FFmpeg: {ffmpeg_version}")
    except:
        print("❌ FFmpeg未安装")
        
    # 检查Whisper
    try:
        whisper._download = None  # 禁用自动下载
        print("✅ Whisper可用")
    except Exception as e:
        print(f"❌ Whisper问题: {e}")

if __name__ == "__main__":
    check_system()
```

## 2. 使用示例脚本

```python
# example_usage.py
from video_whisper_gpu import VideoWhisperTranscriber
import os

def example_single_video():
    """处理单个视频示例"""
    transcriber = VideoWhisperTranscriber(model_size="large", device="auto")
    
    result = transcriber.process_video(
        video_path="你的视频文件.mp4",
        output_dir="./output",
        language="zh",  # 中文
        task="transcribe"
    )
    
    if result:
        print("转录文本:")
        print(result['text'][:500] + "...")  # 打印前500字符

def example_batch_processing():
    """批量处理示例"""
    transcriber = VideoWhisperTranscriber(model_size="medium", device="auto")
    
    results = transcriber.batch_process(
        video_folder="./videos",  # 视频文件夹
        output_dir="./output",
        language="zh"
    )
    
    print(f"成功处理 {len(results)} 个视频")

def example_custom_settings():
    """自定义设置示例"""
    transcriber = VideoWhisperTranscriber(model_size="large", device="cuda")
    
    # 处理视频并获取详细结果
    result = transcriber.process_video("video.mp4")
    
    if result:
        # 访问分段信息
        for segment in result['segments'][:5]:  # 前5个片段
            print(f"{segment['start']:.1f}s - {segment['end']:.1f}s: {segment['text']}")

if __name__ == "__main__":
    # 运行示例
    example_single_video()
```

## 3. 命令行使用

```bash
# 处理单个视频
python video_processor.py "path/to/your/video.mp4" -m large -l zh -o ./output

# 批量处理文件夹
python video_processor.py "path/to/video/folder" -m medium -l zh -o ./batch_output

# 使用翻译功能（英文视频翻译成中文）
python video_processor.py "english_video.mp4" -m large -t translate -l en
```