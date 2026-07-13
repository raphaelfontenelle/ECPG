"""
Local LLM Wrapper
Wrapper que integra modelos locais ao ECPG mantendo interface compatvel
Suporta duas abordagens:
1. QWEN3-VL puro (frames + cdigo)
2. Hbrido (LLaVA vdeo + QWEN3-VL cdigo)
"""

import os
import shutil
import datetime
from typing import Dict, Optional, List
from video_frame_extractor import extract_video_frames
from qwen3_vl_manager import Qwen3VLManager
from llava_video_manager import LLaVAVideoManager
import config


class LocalLLMWrapper:
    """
    Wrapper que expe interface compatvel com LLMManager
    mas usa modelos locais
    """
    
    def __init__(
        self,
        mode: str = "qwen_pure",
        qwen_model_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        llava_model_path: str = "D:/models/llava-next-video-7b",
        prompts_dir: str = "prompts"
    ):
        """
        Inicializa wrapper de LLMs locais
        
        Args:
            mode: Modo de operao
                - "qwen_pure": QWEN3-VL para tudo (frames + cdigo)
                - "hybrid": LLaVA (vdeo) + QWEN3-VL (cdigo)
            qwen_model_path: Caminho para QWEN3-VL
            llava_model_path: Caminho para LLaVA
            prompts_dir: Diretorio para salvar prompts
        """
        self.mode = mode
        self.prompts_dir = prompts_dir
        
        # Criar diretorio para salvar prompts
        print(f"[LOCAL LLM DEBUG] Creating prompts dir: {self.prompts_dir}")
        print(f"[LOCAL LLM DEBUG] Absolute path: {os.path.abspath(self.prompts_dir)}")
        os.makedirs(self.prompts_dir, exist_ok=True)
        
        print(f"[LOCAL LLM] Initializing in mode: {mode}")
        
        # Carregar modelos conforme modo
        if mode == "qwen_pure":
            print("[LOCAL LLM] Loading QWEN3-VL for video analysis and code generation...")
            self.qwen = Qwen3VLManager(qwen_model_path, save_prompts=True, prompts_dir=prompts_dir)
            self.llava = None
            
        elif mode == "hybrid":
            print("[LOCAL LLM] Loading LLaVA for video analysis...")
            self.llava = LLaVAVideoManager(llava_model_path)
            print("[LOCAL LLM] Loading QWEN3-VL for code generation...")
            self.qwen = Qwen3VLManager(qwen_model_path, save_prompts=True, prompts_dir=prompts_dir)
            
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'qwen_pure' or 'hybrid'")
        
        # Metadata (compatibilidade com LLMManager)
        self.provider = "local"
        self.model_key = mode
        
        print(f"[LOCAL LLM] Initialization complete!")
    
    def _save_prompt_and_response(
        self,
        prompt: str,
        response: str,
        prompt_type: str,
        gen_num: int,
        pop_num: int,
        iteration: Optional[int] = None,
        video_paths: Optional[List[str]] = None
    ):
        """
        Salva prompt e resposta com formato detalhado (compativel com Claude)
        
        Args:
            prompt: Texto do prompt
            response: Resposta do LLM
            prompt_type: Tipo ('initial_policy', 'variation', 'improve_policy', 'analyze_video')
            gen_num: Numero da geracao
            pop_num: Numero da populacao
            iteration: Numero da iteracao (None para initial/variation)
            video_paths: Lista de caminhos de videos (opcional)
        """
        if not config.SAVE_PROMPTS_AND_FEEDBACK:
            return
        
        # Timestamp
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Nome do arquivo
        if iteration is None:
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_{prompt_type}"
        else:
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_iter{iteration}_{prompt_type}"
        
        # Salvar prompt
        prompt_file = os.path.join(self.prompts_dir, f"{base_name}_prompt.txt")
        with open(prompt_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PROMPT TYPE: {prompt_type}\n")
            f.write(f"MODEL: QWEN3-VL-8B (local)\n")
            f.write(f"MODE: {self.mode}\n")
            f.write(f"GENERATION: {gen_num}\n")
            f.write(f"POPULATION: {pop_num}\n")
            if iteration is not None:
                f.write(f"ITERATION: {iteration}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(prompt)
            
            # Adicionar info de videos se presente
            if video_paths:
                f.write("\n\n" + "=" * 80 + "\n")
                f.write(f"\nVIDEOS ATTACHED: {len(video_paths)}\n")
                for i, vpath in enumerate(video_paths, 1):
                    f.write(f"  {i}. {vpath}\n")
        
        # Salvar response
        response_file = os.path.join(self.prompts_dir, f"{base_name}_response.txt")
        with open(response_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"RESPONSE FROM: QWEN3-VL-8B\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(response)
        
        # Copiar videos para prompts directory
        if video_paths and config.SAVE_PROMPTS_AND_FEEDBACK:
            for i, video_path in enumerate(video_paths, 1):
                if os.path.exists(video_path):
                    video_ext = os.path.splitext(video_path)[1]
                    video_dest = os.path.join(self.prompts_dir, f"{base_name}_video{i}{video_ext}")
                    try:
                        shutil.copy2(video_path, video_dest)
                    except Exception as e:
                        print(f"[LOCAL LLM] Warning: Could not copy video {video_path}: {e}")

    
    def _supports_video(self) -> bool:
        """Indica se suporta vdeo (sempre True para modelos locais)"""
        return True
    
    def analyze_video(
        self,
        video_path: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0,
        iteration: int = 0,
        is_reference: bool = False
    ) -> str:
        """
        Analisa vdeo e retorna feedback textual
        
        Args:
            video_path: Caminho para o vdeo
            env_info: Informaes do ambiente
            gen_num: Nmero da gerao
            pop_num: Nmero da populao  
            iteration: Nmero da iterao
            is_reference: Se True, e um video de demonstracao (agente bem treinado)
            
        Returns:
            Anlise textual do vdeo
        """
        if self.mode == "hybrid" and self.llava is not None:
            # Usar LLaVA para anlise de vdeo completo
            print(f"[LOCAL LLM] Using LLaVA for video analysis (native video)")
            return self.llava.analyze_video_behavior(
                video_path=video_path,
                env_info=env_info,
                gen_num=gen_num,
                pop_num=pop_num,
                iteration=iteration
            )
        
        else:
            # Usar QWEN3-VL com frames extrados
            print(f"[LOCAL LLM] Using QWEN3-VL for video analysis ({config.NUM_FRAMES_PER_VIDEO} frames)")
            
            # Extrair frames conforme configurado
            frames_dir = os.path.join(
                os.path.dirname(video_path),
                "temp_frames"
            )
            
            frame_paths = extract_video_frames(
                video_path,
                num_frames=config.NUM_FRAMES_PER_VIDEO,
                output_dir=frames_dir,
                fast=True
            )
            
            # Criar prompt de analise (diferente para reference demo)
            if is_reference:
                analysis_prompt = f"""Analyze this REFERENCE DEMONSTRATION video from a well-trained agent in '{env_info['name']}'.

This is an example of GOOD performance. Describe:
1. What successful strategies the agent uses
2. Optimal movement patterns and control
3. Key behaviors that lead to success
4. What makes this performance effective

Be specific and focus on what works well."""
            else:
                analysis_prompt = f"""You are analyzing EXACTLY {len(frame_paths)} frames from the '{env_info['name']}' environment.

IMPORTANT: In your analysis, refer to these as "{len(frame_paths)} frames" (not any other number).

Describe:
1. What actions the agent takes across these {len(frame_paths)} frames
2. Movement patterns and strategies observed
3. Problems or issues visible
4. Suggestions for improvement

Be specific and observational. Start your response by acknowledging you're analyzing {len(frame_paths)} frames."""
            
            # Analisar com QWEN3-VL
            analysis = self.qwen.analyze_video_from_frames(
                frame_paths=frame_paths,
                analysis_prompt=analysis_prompt
            )
            
            # Salvar prompt e response com video
            self._save_prompt_and_response(
                prompt=analysis_prompt,
                response=analysis,
                prompt_type="analyze_video",
                gen_num=gen_num,
                pop_num=pop_num,
                iteration=iteration,
                video_paths=[video_path] if os.path.exists(video_path) else None
            )
            
            # Salvar descricao do video separadamente (compativel com Claude)
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            desc_file = os.path.join(
                self.prompts_dir,
                f"{timestamp}_gen{gen_num}_pop{pop_num}_iter{iteration}_video_description.txt"
            )
            with open(desc_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"VIDEO ANALYSIS FOR: {env_info['name']}\n")
                f.write(f"VIDEO PATH: {video_path}\n")
                f.write(f"GENERATION: {gen_num}\n")
                f.write(f"POPULATION: {pop_num}\n")
                f.write(f"ITERATION: {iteration}\n")
                f.write("=" * 80 + "\n\n")
                f.write(analysis)
            
            # Limpar frames temporrios
            if os.path.exists(frames_dir):
                shutil.rmtree(frames_dir)
            
            return analysis
    
    def generate_initial_policy(
        self,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0
    ) -> str:
        """
        Gera poltica inicial com validacao e retry
        Sempre usa QWEN3-VL para cdigo
        
        Args:
            env_info: Informaes do ambiente
            gen_num: Nmero da gerao
            pop_num: Nmero da populao
            
        Returns:
            Cdigo Python da poltica
        """
        print(f"[LOCAL LLM] Generating initial policy with QWEN3-VL (with validation)")
        
        # Construir prompt
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "You are an expert in control systems and algorithms.\n\n"
            "Design a controller for this environment. You can use ANY approach:\n"
            "- PID control\n"
            "- State machines  \n"
            "- Heuristic rules\n"
            "- Neural networks\n"
            "- Mathematical models\n"
            "- Any other control method\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            "TASK:\n"
            "Create a Python class that:\n"
            "1. Follows the EXACT template structure (see examples below)\n"
            "2. Takes state and returns action within valid range\n"
            "3. Uses smart control logic (PID, thresholds, state machines, etc.)\n"
            "4. Is well-structured and efficient\n\n"
            "CRITICAL: Return ONLY the complete Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Usar retry com validacao
        code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        # Salvar prompt e response detalhadamente
        self._save_prompt_and_response(
            prompt=prompt + "\n" + self._get_template_examples(),
            response=code,
            prompt_type="initial_policy",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=None
        )
        
        return code
    
    def improve_policy(
        self,
        current_code: str,
        feedback: Dict,
        env_info: Dict,
        video_path: Optional[str] = None,
        gen_num: int = 0,
        pop_num: int = 0,
        iteration: int = 0
    ) -> str:
        """
        Melhora poltica existente baseado em feedback
        
        Args:
            current_code: Cdigo atual
            feedback: Dicionrio com feedback (rewards, errors, etc.)
            env_info: Informaes do ambiente
            video_path: Caminho para vdeo (opcional)
            gen_num: Nmero da gerao
            pop_num: Nmero da populao
            iteration: Nmero da iterao
            
        Returns:
            Cdigo Python melhorado
        """
        print(f"[LOCAL LLM] Improving policy with QWEN3-VL")
        
        # Construir feedback textual (com metricas se habilitado)
        feedback_text = self._build_feedback_text(feedback, env_info, video_path)
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "Improve this controller based on performance feedback.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}\n"
            f"{feedback_text}\n"
            "CURRENT CONTROLLER:\n"
            f"{current_code}\n\n"
            "TASK:\n"
            "Improve the controller to address the problems identified.\n"
            "Maintain the same interface but fix issues and improve performance.\n\n"
            "CRITICAL: Return ONLY the complete improved Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        improved_code = self.qwen.generate_code(
            prompt=prompt
        )
        
        cleaned_code = self._clean_code(improved_code)
        
        # Salvar prompt e response detalhadamente (com video se disponivel)
        video_paths = [video_path] if video_path and os.path.exists(video_path) else None
        self._save_prompt_and_response(
            prompt=prompt,
            response=cleaned_code,
            prompt_type="improve_policy",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=iteration,
            video_paths=video_paths
        )
        
        return cleaned_code
    
    def generate_variation(
        self,
        base_code: str,
        parent_rewards: list,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0
    ) -> str:
        """
        Gera variao de uma poltica base com validacao
        
        Args:
            base_code: Cdigo base
            parent_rewards: Rewards dos pais
            env_info: Informaes do ambiente
            gen_num: Nmero da gerao
            pop_num: Nmero da populao
            
        Returns:
            Cdigo Python da variao
        """
        print(f"[LOCAL LLM] Generating variation with QWEN3-VL (with validation)")
        
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "Create a VARIATION of this controller.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            f"Parent reward: {max(parent_rewards) if parent_rewards else 'N/A'}\n\n"
            "BASE CONTROLLER:\n"
            f"{base_code}\n\n"
            "TASK:\n"
            "Create a moderate variation that:\n"
            "1. Keeps the EXACT template structure (class Policy, __init__, __call__)\n"
            "2. Adjusts parameters, thresholds, or logic\n"
            "3. Maintains code structure and interface\n"
            "4. Explores improvements incrementally\n\n"
            "CRITICAL: Return ONLY the complete Python code for the variation.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Usar retry com validacao
        variation_code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        # Salvar prompt e response
        self._save_prompt_and_response(
            prompt=prompt + "\n" + self._get_template_examples(),
            response=variation_code,
            prompt_type="variation",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=None
        )
        
        return variation_code
    
    def generate_aggressive_variation(
        self,
        base_code: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0
    ) -> str:
        """
        Gera variao agressiva (mudanas drsticas) com validacao
        
        Args:
            base_code: Cdigo base
            env_info: Informaes do ambiente
            gen_num: Nmero da gerao
            pop_num: Nmero da populao
            
        Returns:
            Cdigo Python da variao agressiva
        """
        print(f"[LOCAL LLM] Generating aggressive variation with QWEN3-VL (with validation)")
        
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "Create a BOLD, EXPERIMENTAL variation of this controller.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            "BASE CONTROLLER:\n"
            f"{base_code}\n\n"
            "TASK:\n"
            "Create a radically different version that:\n"
            "1. MUST maintain template structure (class Policy, __init__, __call__)\n"
            "2. Explores new control paradigms (PID, neural, state machines, etc.)\n"
            "3. Tests creative solutions\n"
            "4. May use completely different parameters or logic\n"
            "5. Takes risks to discover better approaches\n\n"
            "CRITICAL: Return ONLY the complete Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Usar retry com validacao
        aggressive_code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        return aggressive_code
    
    def fix_errors(
        self,
        broken_code: str,
        error_message: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0,
        iteration: int = 0
    ) -> str:
        """
        Corrige erros no cdigo
        
        Args:
            broken_code: Cdigo com erro
            error_message: Mensagem de erro
            env_info: Informaes do ambiente
            gen_num: Nmero da gerao
            pop_num: Nmero da populao
            iteration: Nmero da iterao
            
        Returns:
            Cdigo Python corrigido
        """
        print(f"[LOCAL LLM] Fixing code errors with QWEN3-VL")
        
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "Fix the errors in this controller code.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}\n"
            f"ERROR MESSAGE:\n{error_message}\n\n"
            "BROKEN CODE:\n"
            f"{broken_code}\n\n"
            "TASK:\n"
            "Fix the code to eliminate all errors.\n"
            "Maintain the same general logic but ensure it runs correctly.\n\n"
            "CRITICAL: Return ONLY the complete fixed Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        fixed_code = self.qwen.generate_code(
            prompt=prompt
        )
        
        return self._clean_code(fixed_code)
    
    def _get_template_examples(self) -> str:
        """
        Retorna exemplos few-shot do template correto
        Seguindo metodologia de Brown et al., 2020 (GPT-3 paper)
        """
        return """
CRITICAL: Your code MUST follow this EXACT template structure.

TEMPLATE EXAMPLE 1 - Simple PD Controller:
```python
import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.kp = 2.0
        self.kd = 0.5
    
    def __call__(self, state):
        # Extract relevant state components
        position = state[0]
        velocity = state[1]
        
        # PD control
        error = 0.0 - position
        action = self.kp * error + self.kd * velocity
        
        # Clip to valid range
        action = np.clip(action, -1.0, 1.0)
        
        # Return as array
        if self.action_dims == 1:
            return np.array([action])
        else:
            return np.array([action, 0.0])
```

TEMPLATE EXAMPLE 2 - State Machine Controller:
```python
import numpy as np

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        self.phase = 0
        self.step_count = 0
    
    def __call__(self, state):
        # State machine logic
        if self.step_count < 50:
            action = np.array([1.0, 0.0])
        elif self.step_count < 100:
            action = np.array([0.0, 1.0])
        else:
            action = np.array([0.0, 0.0])
        
        self.step_count += 1
        
        # Return correct dimensionality
        if self.action_dims == 1:
            return action[:1]
        return action[:self.action_dims]
```

MANDATORY REQUIREMENTS:
1. Class MUST be named 'Policy' (exactly)
2. __init__ MUST have signature: def __init__(self, state_dims, action_dims)
3. MUST have method: def __call__(self, state)
4. DO NOT use: def compute_action() 
5. DO NOT use: def forward() 
6. DO NOT use: def get_action() 
7. Return type: np.array with correct action_dims

COMMON ERRORS TO AVOID:
 Using wrong method name (compute_action, forward, etc.)
 Wrong __init__ signature (missing state_dims, action_dims)
 Wrong class name (Controller, Agent, etc.)
 Not returning numpy array
 Wrong action dimensions

"""
    
    def _validate_template(self, code: str) -> tuple[bool, str]:
        """
        Valida se codigo segue template obrigatorio
        
        Returns:
            (is_valid, error_message)
        """
        errors = []
        
        # CRTICO: Verificar se N est usando PyTorch/Deep Learning
        if "nn.Module" in code or "torch.nn" in code:
            errors.append("CRITICAL: Do NOT use PyTorch nn.Module - this is a SIMPLE controller, not deep learning")
        
        if "super(Policy, self).__init__()" in code or "super().__init__()" in code:
            errors.append("CRITICAL: Do NOT use super().__init__() - class Policy should NOT inherit from anything")
        
        # Verificar class Policy() - N Policy(nn.Module)
        if "class Policy" not in code:
            errors.append("Missing 'class Policy' - class name MUST be 'Policy'")
        elif "class Policy(" in code and "class Policy():" not in code:
            errors.append("CRITICAL: Use 'class Policy():' NOT 'class Policy(nn.Module)' or any other inheritance")
        
        # Verificar __init__ com parametros corretos (PLURAL: state_dims, action_dims)
        if "def __init__(self, state_dims, action_dims)" not in code:
            if "def __init__(self, state_dim, action_dim)" in code:
                errors.append("WRONG PARAMETER NAMES: Use 'state_dims' and 'action_dims' (PLURAL) not 'state_dim, action_dim'")
            else:
                errors.append("Missing 'def __init__(self, state_dims, action_dims)' - this EXACT signature is MANDATORY")
        
        # Verificar __call__
        if "def __call__(self, state)" not in code:
            errors.append("Missing 'def __call__(self, state)' - this method is MANDATORY")
        
        # Detectar metodos incorretos comuns
        wrong_methods = []
        if "def compute_action" in code:
            wrong_methods.append("compute_action")
        if "def forward" in code:
            wrong_methods.append("forward")
        if "def get_action" in code:
            wrong_methods.append("get_action")
        
        if wrong_methods:
            errors.append(f"Found FORBIDDEN method names: {', '.join(wrong_methods)} - you MUST use 'def __call__(self, state)' ONLY")
        
        # Verificar se nao est gerando codigo de treinamento
        training_keywords = ["def train", "optimizer", "loss.backward()", "class Agent", "class DDPGAgent"]
        found_training = [kw for kw in training_keywords if kw in code]
        if found_training:
            errors.append(f"CRITICAL: Do NOT generate training code! Found: {', '.join(found_training)} - We only need the Policy class")
        
        is_valid = len(errors) == 0
        error_message = "\n  - ".join([""] + errors) if errors else ""
        
        return is_valid, error_message
    
    def _generate_code_with_retry(
        self,
        prompt: str,
        gen_num: int = 0,
        pop_num: int = 0,
        max_attempts: int = 3
    ) -> str:
        """
        Gera codigo com validacao e retry
        Seguindo metodologia de Shinn et al., 2023 (Reflexion) e Chen et al., 2023
        
        Args:
            prompt: Prompt inicial
            gen_num: Numero da geracao (para logging)
            pop_num: Numero da populacao (para logging)
            max_attempts: Maximo de tentativas (default: 3)
            
        Returns:
            Codigo valido ou levanta excecao
        """
        # Adicionar few-shot examples ao prompt inicial
        full_prompt = prompt + "\n" + self._get_template_examples()
        
        for attempt in range(1, max_attempts + 1):
            print(f"[LOCAL LLM] Code generation attempt {attempt}/{max_attempts} (Gen {gen_num}, Pop {pop_num})")
            
            # Gerar codigo
            code = self.qwen.generate_code(full_prompt)
            code = self._clean_code(code)
            
            # Validar template
            is_valid, error_message = self._validate_template(code)
            
            if is_valid:
                print(f"[LOCAL LLM]  Template validation PASSED on attempt {attempt}")
                return code
            
            # Template invalido - dar feedback ao LLM
            print(f"[LOCAL LLM]  Template validation FAILED on attempt {attempt}")
            print(f"[LOCAL LLM] Errors:{error_message}")
            
            if attempt < max_attempts:
                # Adicionar feedback especifico ao prompt
                feedback_intensity = "CRITICAL" if attempt == 2 else "IMPORTANT"
                full_prompt += f"""

{feedback_intensity}: TEMPLATE VALIDATION ERROR (Attempt {attempt}/{max_attempts})

TEMPLATE VALIDATION FAILED:{error_message}

Your previous code did NOT follow the required template structure.
You MUST regenerate the code following the EXACT template requirements shown above.

Remember:
1. Class name MUST be 'Policy'
2. __init__ MUST have: def __init__(self, state_dims, action_dims)
3. MUST have method: def __call__(self, state)
4. DO NOT use other method names like compute_action, forward, etc.

Please regenerate the COMPLETE code following the template correctly.
"""
        
        # Se chegou aqui, falhou todas as tentativas
        error_msg = f"Failed to generate valid code after {max_attempts} attempts. Last errors:{error_message}"
        print(f"[LOCAL LLM]  {error_msg}")
        raise RuntimeError(error_msg)

    def _build_env_description(self, env_info: Dict) -> str:
        """Constri descrio COMPLETA do ambiente (igual ao llm_manager.py)"""
        
        # Build rich environment description
        env_description = "ENVIRONMENT INFORMATION:\n"
        env_description += f"- Name: {env_info['name']}\n"
        env_description += f"- Category: {env_info.get('category', 'Unknown')}\n"
        env_description += f"- Difficulty: {env_info.get('difficulty', 'Unknown')}\n"
        env_description += f"- Description: {env_info['description']}\n\n"
        
        # Add Action Space details with TABLE FORMAT
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail['type']}\n"
            env_description += "=" * 80 + "\n"
            env_description += f"{'Num':<5} {'Action':<40} {'Range':<15} {'Name':<10}\n"
            env_description += "-" * 80 + "\n"
            for action in action_detail['actions']:
                range_str = f"{action['min']} to {action['max']}"
                env_description += f"{action['num']:<5} {action['action']:<40} {range_str:<15} {action['name']:<10}\n"
            env_description += "=" * 80 + "\n\n"
        else:
            env_description += f"- Action Space: {env_info['action_type']} ({env_info['action_dims']} dimensions)\n"
            env_description += f"- Action Details: {env_info.get('action_info', 'N/A')}\n\n"
        
        # Add Observation Space details with TABLE FORMAT
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail['type']}\n"
            env_description += "=" * 90 + "\n"
            env_description += f"{'Num':<5} {'Observation':<45} {'Name':<15} {'Type':<25}\n"
            env_description += "-" * 90 + "\n"
            # Show ALL observations (no limit)
            for obs in obs_detail['observations']:
                env_description += f"{obs['num']:<5} {obs['observation']:<45} {obs['name']:<15} {obs['unit']:<25}\n"
            env_description += "=" * 90 + "\n\n"
        else:
            env_description += f"- Observation Space: {env_info['obs_type']} ({env_info['obs_dims']} dimensions)\n"
            env_description += f"- Observation Details: {env_info.get('observation_info', 'N/A')}\n\n"
        
        # Add Reward info
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += "REWARD STRUCTURE:\n"
            env_description += f"  Goal: {reward_info.get('goal', 'Maximize reward')}\n"
            if 'formula' in reward_info:
                env_description += f"  Formula: {reward_info['formula']}\n"
            env_description += "\n"
        
        return env_description
    
    def _build_feedback_text(self, feedback: Dict, env_info: Dict, video_path: Optional[str]) -> str:
        """Constri texto de feedback com metricas objetivas (se habilitado)"""
        feedback_lines = ["PERFORMANCE FEEDBACK:\n"]
        
        if 'results' in feedback and feedback['results']:
            results = feedback['results']
            feedback_lines.append(f"Average Reward: {results.get('avg', 0):.2f}")
            feedback_lines.append(f"Best Reward: {results.get('best', 0):.2f}")
            feedback_lines.append(f"Worst Reward: {results.get('worst', 0):.2f}")
        
        # Add objective metrics if available (only if flag is enabled)
        if config.SHOW_DETAILED_METRICS and 'metrics' in feedback and feedback['metrics']:
            from metrics_calculator import MetricsCalculator
            temp_calc = MetricsCalculator(env_info['name'])
            metrics_text = temp_calc.format_metrics(feedback['metrics'])
            feedback_lines.append("\n" + metrics_text)
        
        # Check if we have reference demo analysis and visual feedback
        has_reference_analysis = 'reference_demo_analysis' in feedback and feedback['reference_demo_analysis']
        has_visual_feedback = video_path and 'visual_feedback' in feedback
        
        # Add reference demo behavior (if available)
        if has_reference_analysis:
            feedback_lines.append("\n" + "="*70)
            feedback_lines.append("REFERENCE DEMO BEHAVIOR (Well-trained agent):")
            feedback_lines.append(feedback['reference_demo_analysis'])
            feedback_lines.append("="*70 + "\n")
        
        # Add current policy visual analysis (if available)
        if has_visual_feedback:
            feedback_lines.append("\n" + "="*70)
            feedback_lines.append("YOUR CURRENT CONTROLLER BEHAVIOR:")
            feedback_lines.append(feedback['visual_feedback'])
            feedback_lines.append("="*70 + "\n")
        
        # Add goal to replicate reference (if we have both)
        if has_reference_analysis and has_visual_feedback:
            feedback_lines.append("\nYOUR GOAL:")
            feedback_lines.append("Make your controller replicate the REFERENCE DEMO behavior shown above.")
            feedback_lines.append("Compare your current behavior with the reference and identify what needs to change.\n")
        
        return "\n".join(feedback_lines) + "\n"
    
    def _clean_code(self, code: str) -> str:
        """Remove markdown e limpa cdigo"""
        # Remover blocos markdown
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0]
        elif "```" in code:
            code = code.split("```")[1].split("```")[0]
        
        return code.strip()


# Teste
if __name__ == "__main__":
    print("Testing Local LLM Wrapper...")
    
    # Test QWEN pure mode
    print("\n=== Testing QWEN Pure Mode ===")
    wrapper = LocalLLMWrapper(mode="qwen_pure")
    
    print("\nWrapper initialized successfully!")
    print(f"Provider: {wrapper.provider}")
    print(f"Model: {wrapper.model_key}")
