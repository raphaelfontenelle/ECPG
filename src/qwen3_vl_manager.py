"""
QWEN3-VL Manager
Manager para uso do modelo QWEN3-VL local
Suporta mltiplas imagens (frames de vdeo) para anlise
"""

import os
import torch
import threading
import queue
from typing import List, Dict, Optional
from pathlib import Path
from PIL import Image
from datetime import datetime
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info


class Qwen3VLManager:
    """
    Manager para QWEN3-VL
    Aceita mltiplas imagens (ex: 20 frames de um vdeo)
    """
    
    def __init__(self, model_path: str = "Qwen/Qwen3-VL-8B-Instruct", save_prompts: bool = True, prompts_dir: str = "prompts"):
        """
        Inicializa o modelo QWEN3-VL
        
        Args:
            model_path: Caminho para o modelo local
            save_prompts: Se True, salva prompts e respostas
            prompts_dir: Diretorio para salvar prompts
        """
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.save_prompts = save_prompts
        self.prompts_dir = prompts_dir
        self.prompt_counter = 0
        
        # Criar diretorio de prompts se necessario
        if self.save_prompts:
            print(f"[QWEN3-VL DEBUG] Creating prompts dir: {self.prompts_dir}")
            print(f"[QWEN3-VL DEBUG] Absolute path: {os.path.abspath(self.prompts_dir)}")
            os.makedirs(self.prompts_dir, exist_ok=True)
            print(f"[QWEN3-VL] Prompts will be saved to: {self.prompts_dir}")
        
        print(f"[QWEN3-VL] Loading model from {model_path}")
        print(f"[QWEN3-VL] Using device: {self.device}")
        
        # Load model - usar AutoModelForImageTextToText para Qwen3-VL
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto"
        )
        
        # Load processor
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        print(f"[QWEN3-VL] Model loaded successfully!")
    
    def _generate_with_timeout(self, inputs: Dict, timeout_seconds: int = 300, **generate_kwargs) -> Optional[torch.Tensor]:
        """
        Executa model.generate com timeout para evitar travamentos
        
        Args:
            inputs: Inputs do modelo
            timeout_seconds: Timeout em segundos (padrao: 5 minutos)
            **generate_kwargs: Argumentos para model.generate
            
        Returns:
            IDs gerados ou None se timeout
        """
        result_queue = queue.Queue()
        exception_queue = queue.Queue()
        
        def generate_worker():
            try:
                generated_ids = self.model.generate(**inputs, **generate_kwargs)
                result_queue.put(generated_ids)
            except Exception as e:
                exception_queue.put(e)
        
        # Start generation thread
        thread = threading.Thread(target=generate_worker)
        thread.daemon = True
        thread.start()
        
        # Wait for result with timeout
        thread.join(timeout=timeout_seconds)
        
        # Check if thread is still alive (timeout)
        if thread.is_alive():
            print(f"[QWEN3-VL] WARNING: Generation timeout after {timeout_seconds}s!")
            return None
        
        # Check for exceptions
        if not exception_queue.empty():
            raise exception_queue.get()
        
        # Return result
        if not result_queue.empty():
            return result_queue.get()
        
        return None
    
    def _save_prompt_and_response(self, prompt_type: str, prompt: str, response: str, metadata: Optional[Dict] = None):
        """
        Salva prompt e resposta em arquivo
        
        Args:
            prompt_type: Tipo do prompt (code_gen, video_analysis, etc)
            prompt: Prompt enviado
            response: Resposta recebida
            metadata: Metadados adicionais (opcional)
        """
        if not self.save_prompts:
            return
        
        self.prompt_counter += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{prompt_type}_{self.prompt_counter:04d}.txt"
        filepath = os.path.join(self.prompts_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PROMPT TYPE: {prompt_type}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write(f"COUNTER: {self.prompt_counter}\n")
            if metadata:
                f.write(f"METADATA: {metadata}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("PROMPT:\n")
            f.write("-" * 80 + "\n")
            f.write(prompt)
            f.write("\n" + "-" * 80 + "\n\n")
            
            f.write("RESPONSE:\n")
            f.write("-" * 80 + "\n")
            f.write(response)
            f.write("\n" + "-" * 80 + "\n")

    
    def analyze_frames(self, frame_paths: List[str], prompt: str) -> str:
        """
        Analisa mltiplos frames (imagens) com um prompt
        
        Args:
            frame_paths: Lista de caminhos para imagens (frames do vdeo)
            prompt: Prompt de anlise
            
        Returns:
            Resposta do modelo
        """
        # Construir mensagem com mltiplas imagens
        content = []
        
        # Adicionar todas as imagens
        for frame_path in frame_paths:
            content.append({
                "type": "image",
                "image": f"file://{frame_path}"
            })
        
        # Adicionar texto do prompt
        content.append({
            "type": "text",
            "text": prompt
        })
        
        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        
        # Processar com qwen-vl-utils
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        image_inputs, video_inputs = process_vision_info(messages, image_patch_size=16)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)
        
        # Generate (optimized: 512 tokens suficiente para analise de video)
        # Timeout de 2 minutos para analise de video
        generated_ids = self._generate_with_timeout(
            inputs,
            timeout_seconds=120,
            max_new_tokens=512
        )
        
        # Check timeout
        if generated_ids is None:
            print("[QWEN3-VL] ERROR: Video analysis timeout! Returning fallback.")
            return "ERROR: Video analysis timeout - unable to analyze video within time limit."
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        
        response = output_text[0]
        
        # Salvar prompt e resposta
        self._save_prompt_and_response(
            prompt_type="video_analysis",
            prompt=prompt,
            response=response,
            metadata={"num_frames": len(frame_paths)}
        )
        
        return response
    
    def generate_code(self, prompt: str, context: Optional[str] = None) -> str:
        """
        Gera cdigo Python baseado em prompt
        
        Args:
            prompt: Prompt de gerao
            context: Contexto adicional (opcional)
            
        Returns:
            Cdigo gerado
        """
        full_prompt = prompt
        if context:
            full_prompt = f"{context}\n\n{prompt}"
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": full_prompt}
                ]
            }
        ]
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)
        
        # Generate (OTIMIZADO: 2048 tokens maximo, suficiente para policies)
        # NOTA: 4096 tokens leva muito tempo e pode travar
        # Timeout de 5 minutos (300s) para evitar travamentos
        generated_ids = self._generate_with_timeout(
            inputs,
            timeout_seconds=300,
            max_new_tokens=2048,  # Reduzido de 4096 para 2048
            temperature=0.7,
            top_p=0.8,
            do_sample=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id
        )
        
        # Check timeout
        if generated_ids is None:
            print("[QWEN3-VL] ERROR: Code generation timeout! Returning fallback code.")
            return "# TIMEOUT ERROR: Code generation took too long\nimport numpy as np\nclass Policy():\n    def __init__(self, state_dims, action_dims):\n        pass\n    def __call__(self, state):\n        return np.zeros(2)"
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        
        response = output_text[0]
        
        # Salvar prompt e resposta
        self._save_prompt_and_response(
            prompt_type="code_generation",
            prompt=full_prompt,
            response=response,
            metadata={"has_context": context is not None}
        )
        
        return response
    
    def analyze_video_from_frames(self, frame_paths: List[str], analysis_prompt: str) -> str:
        """
        Analisa vdeo a partir de frames extrados
        
        Args:
            frame_paths: Lista de caminhos para frames
            analysis_prompt: Prompt de anlise
            
        Returns:
            Anlise do vdeo
        """
        print(f"[QWEN3-VL] Analyzing {len(frame_paths)} frames...")
        
        # Usar analyze_frames
        analysis = self.analyze_frames(frame_paths, analysis_prompt)
        
        print(f"[QWEN3-VL] Analysis complete ({len(analysis)} chars)")
        return analysis
    
    def improve_code(self, current_code: str, feedback: str, env_info: Dict) -> str:
        """
        Melhora cdigo baseado em feedback
        
        Args:
            current_code: Cdigo atual
            feedback: Feedback de anlise
            env_info: Informaes do ambiente
            
        Returns:
            Cdigo melhorado
        """
        prompt = f"""You are improving a robot control policy.

ENVIRONMENT: {env_info['name']}
- Actions: {env_info['action_dims']} dimensions
- Observations: {env_info['obs_dims']} dimensions

CURRENT CODE:
```python
{current_code}
```

VIDEO ANALYSIS FEEDBACK:
{feedback}

Based on this feedback, generate an IMPROVED version of the controller.

CRITICAL REQUIREMENTS:
1. Return ONLY the complete Python code
2. Keep the same structure and function signatures
3. Focus improvements on the issues mentioned in feedback
4. Do NOT add explanations outside the code

Return the improved code:"""
        
        return self.generate_code(prompt)
    
    def generate_initial_policy(self, env_info: Dict) -> str:
        """
        Gera poltica inicial para o ambiente
        
        Args:
            env_info: Informaes do ambiente
            
        Returns:
            Cdigo da poltica inicial
        """
        prompt = f"""Generate a robot controller for the following environment:

ENVIRONMENT: {env_info['name']}
- Description: {env_info.get('description', 'Control task')}
- Action Space: {env_info['action_dims']} dimensions ({env_info.get('action_type', 'continuous')})
- Observation Space: {env_info['obs_dims']} dimensions

Generate a complete Python controller class with:
1. __init__(self) method
2. forward(self, obs) method that takes observations and returns actions
3. Appropriate control strategy for this environment

CRITICAL: Return ONLY the Python code, no explanations.

```python"""
        
        code = self.generate_code(prompt)
        
        # Ensure it starts with proper code
        if not code.strip().startswith('class') and not code.strip().startswith('import'):
            # Try to extract code block
            if '```python' in code:
                code = code.split('```python')[1].split('```')[0]
            elif '```' in code:
                code = code.split('```')[1].split('```')[0]
        
        return code.strip()
