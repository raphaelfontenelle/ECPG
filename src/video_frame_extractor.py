"""
Video Frame Extractor
Extrai N frames uniformemente distribuídos de um vídeo usando FFmpeg
Para uso com LLMs de visão que não aceitam vídeo nativo (ex: QWEN2-VL, QWEN3-VL)
"""

import os
import subprocess
from pathlib import Path
from typing import List, Optional
import tempfile


class VideoFrameExtractor:
    """
    Extrai frames uniformemente distribuídos de vídeos
    Útil para LLMs que aceitam múltiplas imagens mas não vídeo nativo
    """
    
    def __init__(self, ffmpeg_path: str = "ffmpeg"):
        """
        Inicializa o extrator
        
        Args:
            ffmpeg_path: Caminho para executável do FFmpeg
        """
        self.ffmpeg_path = ffmpeg_path
        self._verify_ffmpeg()
    
    def _verify_ffmpeg(self):
        """Verifica se FFmpeg está disponível"""
        try:
            subprocess.run(
                [self.ffmpeg_path, "-version"],
                capture_output=True,
                check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError(
                f"FFmpeg not found at '{self.ffmpeg_path}'. "
                "Please install FFmpeg or provide correct path."
            )
    
    def get_video_duration(self, video_path: str) -> float:
        """
        Obtém duração do vídeo em segundos
        
        Args:
            video_path: Caminho para o arquivo de vídeo
            
        Returns:
            Duração em segundos
        """
        cmd = [
            self.ffmpeg_path,
            "-i", video_path,
            "-f", "null",
            "-"
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        # Parse duration from stderr
        for line in result.stderr.split('\n'):
            if 'Duration:' in line:
                time_str = line.split('Duration:')[1].split(',')[0].strip()
                h, m, s = time_str.split(':')
                duration = float(h) * 3600 + float(m) * 60 + float(s)
                return duration
        
        raise ValueError(f"Could not determine duration of video: {video_path}")
    
    def extract_frames(
        self,
        video_path: str,
        num_frames: int = 20,
        output_dir: Optional[str] = None,
        output_format: str = "jpg",
        quality: int = 2
    ) -> List[str]:
        """
        Extrai N frames uniformemente distribuídos do vídeo
        
        Args:
            video_path: Caminho para o arquivo de vídeo
            num_frames: Número de frames a extrair (padrão: 20)
            output_dir: Diretório de saída (None = temp dir)
            output_format: Formato das imagens (jpg, png)
            quality: Qualidade JPEG (1=melhor, 31=pior)
            
        Returns:
            Lista de caminhos para os frames extraídos
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Criar diretório de saída
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="video_frames_")
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        # Obter duração do vídeo
        duration = self.get_video_duration(video_path)
        
        # Calcular timestamps uniformemente distribuídos
        # Começar em 5% e terminar em 95% para evitar frames pretos no início/fim
        start_time = duration * 0.05
        end_time = duration * 0.95
        time_span = end_time - start_time
        
        timestamps = [
            start_time + (time_span * i / (num_frames - 1))
            for i in range(num_frames)
        ]
        
        frame_paths = []
        
        print(f"[FRAME EXTRACTOR] Extracting {num_frames} frames from video...")
        print(f"[FRAME EXTRACTOR] Video duration: {duration:.2f}s")
        print(f"[FRAME EXTRACTOR] Time range: {start_time:.2f}s - {end_time:.2f}s")
        
        # Extrair cada frame
        for idx, timestamp in enumerate(timestamps):
            output_path = os.path.join(
                output_dir,
                f"frame_{idx:03d}.{output_format}"
            )
            
            cmd = [
                self.ffmpeg_path,
                "-ss", str(timestamp),  # Seek to timestamp
                "-i", video_path,
                "-frames:v", "1",  # Extract 1 frame
                "-q:v", str(quality),  # Quality
                "-y",  # Overwrite
                output_path
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                print(f"[WARNING] Failed to extract frame {idx} at {timestamp:.2f}s")
                continue
            
            frame_paths.append(output_path)
        
        print(f"[FRAME EXTRACTOR] Successfully extracted {len(frame_paths)} frames")
        print(f"[FRAME EXTRACTOR] Output directory: {output_dir}")
        
        return frame_paths
    
    def extract_frames_fast(
        self,
        video_path: str,
        num_frames: int = 20,
        output_dir: Optional[str] = None,
        output_format: str = "jpg"
    ) -> List[str]:
        """
        Versão otimizada que extrai todos os frames em um único comando
        Mais rápido mas menos controle sobre timestamps exatos
        
        Args:
            video_path: Caminho para o arquivo de vídeo
            num_frames: Número de frames a extrair
            output_dir: Diretório de saída (None = temp dir)
            output_format: Formato das imagens
            
        Returns:
            Lista de caminhos para os frames extraídos
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        # Criar diretório de saída
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="video_frames_")
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        output_pattern = os.path.join(output_dir, f"frame_%03d.{output_format}")
        
        # Calcular taxa de frames para extrair N frames uniformemente
        # fps=1/N extrai 1 frame a cada N segundos do vídeo
        duration = self.get_video_duration(video_path)
        fps = num_frames / duration
        
        cmd = [
            self.ffmpeg_path,
            "-i", video_path,
            "-vf", f"fps={fps}",  # Frame rate filter
            "-frames:v", str(num_frames),  # Limit to N frames
            "-q:v", "2",  # Quality
            "-y",  # Overwrite
            output_pattern
        ]
        
        print(f"[FRAME EXTRACTOR FAST] Extracting {num_frames} frames...")
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed: {result.stderr}")
        
        # Listar frames extraídos
        frame_paths = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.startswith("frame_") and f.endswith(f".{output_format}")
        ])
        
        print(f"[FRAME EXTRACTOR FAST] Extracted {len(frame_paths)} frames to {output_dir}")
        
        return frame_paths


def extract_video_frames(
    video_path: str,
    num_frames: int = 20,
    output_dir: Optional[str] = None,
    fast: bool = True
) -> List[str]:
    """
    Função helper para extração rápida de frames
    
    Args:
        video_path: Caminho para o vídeo
        num_frames: Número de frames (padrão: 20)
        output_dir: Diretório de saída
        fast: Usar método rápido (padrão: True)
        
    Returns:
        Lista de caminhos para os frames
    """
    extractor = VideoFrameExtractor()
    
    if fast:
        return extractor.extract_frames_fast(
            video_path,
            num_frames=num_frames,
            output_dir=output_dir
        )
    else:
        return extractor.extract_frames(
            video_path,
            num_frames=num_frames,
            output_dir=output_dir
        )


# Exemplo de uso
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python video_frame_extractor.py <video_path> [num_frames]")
        sys.exit(1)
    
    video_path = sys.argv[1]
    num_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    
    frames = extract_video_frames(video_path, num_frames=num_frames)
    
    print("\nExtracted frames:")
    for frame in frames:
        print(f"  - {frame}")
