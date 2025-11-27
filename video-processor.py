# video_whisper_gpu.py
import whisper
import torch
import moviepy.editor as mp
import ffmpeg
import os
import json
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from datetime import timedelta
import argparse
import sys

class VideoWhisperTranscriber:
    def __init__(self, model_size="large", device="auto"):
        """
        初始化转录器
        Args:
            model_size: whisper模型大小 (tiny, base, small, medium, large)
            device: 运行设备 ('auto', 'cuda', 'cpu')
        """
        self.model_size = model_size
        self.device = device
        
        print("正在加载Whisper模型...")
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 加载模型
        self.model = whisper.load_model(model_size, device=self.device)
        
        print(f"✅ 模型加载完成: {model_size}")
        print(f"✅ 使用设备: {self.device}")
        if self.device == "cuda":
            print(f"✅ GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    def extract_audio_from_video(self, video_path, audio_output_path=None):
        """
        从视频中提取音频
        """
        if audio_output_path is None:
            audio_output_path = Path(video_path).with_suffix('.wav')
        
        print(f"🎵 提取音频: {video_path} -> {audio_output_path}")
        
        try:
            # 使用moviepy提取音频
            video = mp.VideoFileClip(video_path)
            video.audio.write_audiofile(
                str(audio_output_path),
                codec='pcm_s16le',
                fps=16000,
                verbose=False,
                logger=None
            )
            video.close()
            
            # 验证音频文件
            if not os.path.exists(audio_output_path):
                raise Exception("音频文件创建失败")
                
            file_size = os.path.getsize(audio_output_path) / (1024 * 1024)
            print(f"✅ 音频提取完成: {file_size:.1f} MB")
            
            return str(audio_output_path)
            
        except Exception as e:
            print(f"❌ 音频提取失败: {e}")
            # 尝试使用ffmpeg作为备选方案
            try:
                (
                    ffmpeg
                    .input(video_path)
                    .output(str(audio_output_path), ac=1, ar=16000, acodec='pcm_s16le')
                    .overwrite_output()
                    .run(quiet=True)
                )
                print(f"✅ 使用ffmpeg提取音频成功")
                return str(audio_output_path)
            except Exception as e2:
                print(f"❌ ffmpeg提取也失败: {e2}")
                return None
    
    def transcribe_audio(self, audio_path, language=None, task="transcribe"):
        """
        转录音频文件
        """
        print("🎤 开始语音识别...")
        
        try:
            # 执行转录
            result = self.model.transcribe(
                audio_path,
                language=language,
                task=task,
                fp16=(self.device == "cuda"),  # GPU使用半精度
                verbose=False
            )
            
            print(f"✅ 识别完成，共 {len(result['segments'])} 个片段")
            return result
            
        except Exception as e:
            print(f"❌ 转录失败: {e}")
            return None
    
    def format_timestamp(self, seconds):
        """格式化时间戳为 SRT 格式"""
        td = timedelta(seconds=seconds)
        hours = td.seconds // 3600
        minutes = (td.seconds % 3600) // 60
        seconds = td.seconds % 60
        milliseconds = td.microseconds // 1000
        
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"
    
    def save_srt_subtitle(self, segments, srt_path):
        """保存为SRT字幕文件"""
        print(f"📝 生成字幕文件: {srt_path}")
        
        with open(srt_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, 1):
                start_time = self.format_timestamp(segment['start'])
                end_time = self.format_timestamp(segment['end'])
                text = segment['text'].strip()
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    def save_text_transcript(self, text, txt_path):
        """保存纯文本转录结果"""
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(text)
    
    def save_detailed_json(self, result, json_path):
        """保存详细的JSON结果"""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    
    def process_video(self, video_path, output_dir=None, language=None, task="transcribe"):
        """
        处理单个视频文件
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            print(f"❌ 视频文件不存在: {video_path}")
            return None
        
        # 设置输出目录
        if output_dir is None:
            output_dir = video_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
        
        base_name = video_path.stem
        temp_audio_path = output_dir / f"{base_name}_temp.wav"
        
        try:
            # 1. 提取音频
            audio_path = self.extract_audio_from_video(video_path, temp_audio_path)
            if not audio_path:
                return None
            
            # 2. 转录音频
            result = self.transcribe_audio(audio_path, language, task)
            if not result:
                return None
            
            # 3. 保存各种格式的结果
            # SRT字幕
            srt_path = output_dir / f"{base_name}.srt"
            self.save_srt_subtitle(result["segments"], srt_path)
            
            # 纯文本
            txt_path = output_dir / f"{base_name}.txt"
            self.save_text_transcript(result["text"], txt_path)
            
            # 详细JSON
            json_path = output_dir / f"{base_name}_detailed.json"
            self.save_detailed_json(result, json_path)
            
            # 4. 清理临时文件
            if temp_audio_path.exists():
                os.remove(temp_audio_path)
            
            print(f"🎉 处理完成! 生成文件:")
            print(f"   📄 字幕: {srt_path}")
            print(f"   📄 文本: {txt_path}")
            print(f"   📄 详情: {json_path}")
            
            return {
                'video': str(video_path),
                'text': result['text'],
                'segments': result['segments'],
                'srt_file': str(srt_path),
                'txt_file': str(txt_path),
                'json_file': str(json_path)
            }
            
        except Exception as e:
            print(f"❌ 处理视频时出错: {e}")
            # 清理临时文件
            if temp_audio_path.exists():
                os.remove(temp_audio_path)
            return None
    
    def batch_process(self, video_folder, output_dir=None, language=None, task="transcribe"):
        """
        批量处理文件夹中的所有视频
        """
        video_folder = Path(video_folder)
        video_files = list(video_folder.glob("*.mp4")) + \
                     list(video_folder.glob("*.avi")) + \
                     list(video_folder.glob("*.mov")) + \
                     list(video_folder.glob("*.mkv"))
        
        if not video_files:
            print(f"❌ 在 {video_folder} 中未找到视频文件")
            return []
        
        print(f"🔍 找到 {len(video_files)} 个视频文件")
        
        results = []
        for video_file in tqdm(video_files, desc="处理视频"):
            result = self.process_video(video_file, output_dir, language, task)
            if result:
                results.append(result)
        
        print(f"✅ 批量处理完成: {len(results)}/{len(video_files)} 个视频处理成功")
        return results

def main():
    parser = argparse.ArgumentParser(description="视频语音转文字工具 (Whisper GPU版)")
    parser.add_argument("input", help="输入视频文件或文件夹路径")
    parser.add_argument("-o", "--output", help="输出目录", default=None)
    parser.add_argument("-m", "--model", choices=["tiny", "base", "small", "medium", "large"], 
                       default="large", help="Whisper模型大小")
    parser.add_argument("-l", "--language", help="语言代码 (如: zh, en, ja)", default=None)
    parser.add_argument("-t", "--task", choices=["transcribe", "translate"], 
                       default="transcribe", help="任务类型: 转录或翻译")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], 
                       default="auto", help="运行设备")
    
    args = parser.parse_args()
    
    # 初始化转录器
    transcriber = VideoWhisperTranscriber(
        model_size=args.model,
        device=args.device
    )
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # 处理单个文件
        transcriber.process_video(
            video_path=input_path,
            output_dir=args.output,
            language=args.language,
            task=args.task
        )
    elif input_path.is_dir():
        # 批量处理
        transcriber.batch_process(
            video_folder=input_path,
            output_dir=args.output,
            language=args.language,
            task=args.task
        )
    else:
        print(f"❌ 输入路径不存在: {input_path}")

if __name__ == "__main__":
    main()