"""
LLaVA-NeXT-Video Manager
Manager para uso do modelo LLaVA-NeXT-Video local
Suporta vídeo completo nativo (não precisa extrair frames)
"""

import os
import torch
import numpy as np
from typing import Dict, Optional
from pathlib import Path
import av
from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor


class LLaVAVideoManager:
    """
    Manager para LLaVA-NeXT-Video
    Aceita vídeo completo diretamente
    """
    
    def __init__(self, model_path: str = "D:/models/llava-next-video-7b"):
        """
        Inicializa o modelo LLaVA-NeXT-Video
        
        Args:
            model_path: Caminho para o modelo local
        """
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"[LLAVA-VIDEO] Loading model from {model_path}")
        print(f"[LLAVA-VIDEO] Using device: {self.device}")
        
        # Load model
        self.model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto"
        )
        
        # Load processor
        self.processor = LlavaNextVideoProcessor.from_pretrained(model_path)
        
        print(f"[LLAVA-VIDEO] Model loaded successfully!")
    
    def read_video_pyav(self, video_path: str, num_frames: int = 8):
        """
        Lê vídeo usando PyAV e extrai frames uniformemente
        
        Args:
            video_path: Caminho para o vídeo
            num_frames: Número de frames a extrair
            
        Returns:
            Array numpy com frames
        """
        container = av.open(video_path)
        
        # Get total frames
        total_frames = container.streams.video[0].frames
        if total_frames == 0:
            # Fallback: decode all frames to count
            total_frames = sum(1 for _ in container.decode(video=0))
            container.seek(0)
        
        # Calculate indices for uniform sampling
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        frames = []
        for i, frame in enumerate(container.decode(video=0)):
            if i in indices:
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == num_frames:
                break
        
        container.close()
        
        return np.stack(frames)
    
    def analyze_video(
        self,
        video_path: str,
        prompt: str,
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        num_frames: int = 8
    ) -> str:
        """
        Analisa um vídeo completo
        
        Args:
            video_path: Caminho para o arquivo de vídeo
            prompt: Prompt de texto
            max_new_tokens: Máximo de tokens na resposta
            temperature: Temperatura para geração
            num_frames: Número de frames a processar do vídeo
            
        Returns:
            Resposta do modelo
        """
        # Ler vídeo
        print(f"[LLAVA-VIDEO] Reading video: {video_path}")
        video_frames = self.read_video_pyav(video_path, num_frames=num_frames)
        
        # Preparar input
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        prompt_text = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=prompt_text,
            videos=video_frames,
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Gerar resposta
        print(f"[LLAVA-VIDEO] Generating response...")
        
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True
            )
        
        # Decode
        generated_text = self.processor.decode(
            output[0],
            skip_special_tokens=True
        )
        
        # Remove prompt from output
        response = generated_text.split("assistant\n")[-1].strip()
        
        return response
    
    def analyze_video_behavior(
        self,
        video_path: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0,
        iteration: int = 0
    ) -> str:
        """
        Analisa vídeo e descreve comportamento do agente
        
        Args:
            video_path: Caminho para o vídeo
            env_info: Informações do ambiente
            gen_num: Número da geração
            pop_num: Número da população
            iteration: Número da iteração
            
        Returns:
            Descrição do comportamento observado
        """
        prompt = (
            f"You are analyzing a video of an agent/controller attempting the '{env_info['name']}' task.\n\n"
            f"TASK DESCRIPTION:\n{env_info['description']}\n\n"
            "Watch the video carefully and provide a detailed description of:\n"
            "1. What is the agent doing? (describe the behavior)\n"
            "2. What works well?\n"
            "3. What problems or issues do you see?\n"
            "4. What specific improvements would you suggest?\n\n"
            "Be specific and observational. Describe what you actually see happening.\n\n"
            "Format your response as:\n"
            "BEHAVIOR: [describe what you see]\n"
            "STRENGTHS: [what works]\n"
            "PROBLEMS: [what fails or could be better]\n"
            "SUGGESTIONS: [specific improvements]\n"
        )
        
        print(f"[LLAVA-VIDEO] Analyzing video for Gen{gen_num} Pop{pop_num} Iter{iteration}")
        
        response = self.analyze_video(
            video_path=video_path,
            prompt=prompt,
            max_new_tokens=1024,
            temperature=0.7,
            num_frames=8  # LLaVA works well with 8 frames
        )
        
        print(f"[LLAVA-VIDEO] Analysis complete!")
        
        return response


# Teste rápido
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python llava_video_manager.py <video_path>")
        print("\nTesting model loading only...")
        
        manager = LLaVAVideoManager()
        print("\nModel loaded successfully!")
    else:
        video_path = sys.argv[1]
        
        print(f"Testing LLaVA-NeXT-Video Manager with video: {video_path}")
        
        manager = LLaVAVideoManager()
        
        prompt = "Describe what you see in this video."
        
        print(f"\nPrompt: {prompt}")
        print("\nAnalyzing video...")
        
        response = manager.analyze_video(video_path, prompt)
        
        print("\nResponse:")
        print(response)
