"""
Ollama LLM Wrapper for ECPG Evolution System
==============================================
Integrates Qwen3-VL-32B (and other models) via Ollama local server.

Interface compatible with LocalLLMWrapper for seamless integration.

Usage:
    from ollama_wrapper import OllamaLLMWrapper
    llm = OllamaLLMWrapper(model="qwen3-vl:32b")
"""

import base64
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import requests
from pathlib import Path
from typing import Dict, List, Optional, Any
import config


class OllamaLLMWrapper:
    """
    Wrapper for Ollama local LLM server.
    Supports Qwen3-VL models with vision capabilities.
    Interface compatible with LocalLLMWrapper.
    """
    
    def __init__(
        self,
        model: str = "qwen3-vl:32b",
        host: str = None,
        prompts_dir: str = "outputs/prompts"
    ):
        """
        Initialize Ollama wrapper.
        
        Args:
            model: Model name in Ollama (e.g., 'qwen3-vl:32b')
            host: Ollama server URL (defaults to OLLAMA_HOST env var or http://localhost:11434)
            prompts_dir: Directory to save prompts for debugging
        """
        self.model = model
        # Check environment variable first, then fall back to parameter or default
        self.host = (host or os.environ.get('OLLAMA_HOST', 'http://localhost:11434')).rstrip('/')
        self.prompts_dir = prompts_dir
        self.timeout = getattr(config, 'OLLAMA_TIMEOUT', 600)
        
        # Metadata (compatibility with LLMManager)
        self.provider = "ollama"
        self.model_key = model
        
        # Verify connection
        self._verify_connection()
        
        # Create prompts directory
        os.makedirs(prompts_dir, exist_ok=True)
        
        print(f"[OllamaLLM] Initialized with model: {model}")
        print(f"[OllamaLLM] Host: {host}")
    
    def _verify_connection(self):
        """Verify Ollama server is running and model is available."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=10)
            response.raise_for_status()
            
            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]
            
            if self.model not in model_names:
                print(f"[OllamaLLM] Warning: Model '{self.model}' not found.")
                print(f"[OllamaLLM] Available models: {model_names}")
                print(f"[OllamaLLM] Run: ollama pull {self.model}")
            else:
                print(f"[OllamaLLM] Model '{self.model}' is available.")
                
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.host}. "
                "Make sure Ollama is running: ollama serve"
            )
    
    def _call_ollama(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        system: Optional[str] = None
    ) -> str:
        """
        Make API call to Ollama.
        
        Args:
            prompt: Text prompt
            images: List of base64-encoded images
            system: System prompt (optional)
            
        Returns:
            Generated text response
        """
        payload = {
            "options": {"num_ctx": 8192},
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        if images:
            payload["images"] = images
            
        if system:
            payload["system"] = system
        
        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            generated_text = result.get('response', '')
            
            # CRITICAL DEBUG: Log if response is empty
            if not generated_text or not generated_text.strip():
                print(f"[OllamaLLM] ERROR: Ollama returned empty response!")
                print(f"[OllamaLLM] Full result: {result}")
                print(f"[OllamaLLM] Prompt length: {len(prompt)} chars")
                print(f"[OllamaLLM] Images: {len(images) if images else 0}")
            
            return generated_text
            
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Ollama request timed out after {self.timeout}s")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama API error: {e}")
    
    def _extract_frames_as_base64(self, video_path: str, num_frames: int = 10) -> List[str]:
        """Extract frames from video and encode as base64."""
        if not os.path.exists(video_path):
            print(f"[OllamaLLM] Warning: Video not found: {video_path}")
            return []
        
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                'ffmpeg', '-i', video_path,
                '-vf', f'select=not(mod(n\\,5)),scale=480:-1',
                '-frames:v', str(num_frames),
                '-update', '1',
                f'{tmpdir}/frame_%03d.png',
                '-y', '-loglevel', 'error'
            ]
            
            try:
                subprocess.run(cmd, check=True, capture_output=True)
            except subprocess.CalledProcessError as e:
                print(f"[OllamaLLM] FFmpeg error: {e}")
                return []
            
            frames = []
            frame_files = sorted(glob.glob(f'{tmpdir}/frame_*.png'))
            
            for frame_path in frame_files[:num_frames]:
                with open(frame_path, 'rb') as f:
                    frames.append(base64.b64encode(f.read()).decode('utf-8'))
            
            return frames
    
    def _build_env_description(self, env_info: Dict) -> str:
        """Build comprehensive environment description."""
        env_description = "ENVIRONMENT INFORMATION:\n"
        env_description += f"- Name: {env_info.get('name', 'Unknown')}\n"
        env_description += f"- Category: {env_info.get('category', 'Unknown')}\n"
        env_description += f"- Difficulty: {env_info.get('difficulty', 'Unknown')}\n"
        env_description += f"- Description: {env_info.get('description', 'N/A')}\n\n"
        
        # Action Space
        if 'action_space_detail' in env_info:
            action_detail = env_info['action_space_detail']
            env_description += f"ACTION SPACE: {action_detail.get('type', 'Unknown')}\n"
            env_description += "=" * 80 + "\n"
            env_description += f"{'Num':<5} {'Action':<40} {'Range':<15} {'Name':<10}\n"
            env_description += "-" * 80 + "\n"
            for action in action_detail.get('actions', []):
                range_str = f"{action.get('min', -1)} to {action.get('max', 1)}"
                env_description += f"{action.get('num', 0):<5} {action.get('action', ''):<40} {range_str:<15} {action.get('name', ''):<10}\n"
            env_description += "=" * 80 + "\n\n"
        else:
            env_description += f"- Action Space: {env_info.get('action_type', 'Box')} ({env_info.get('action_dims', 2)} dimensions)\n"
            env_description += f"- Action Range: [{env_info.get('action_low', -1)}, {env_info.get('action_high', 1)}]\n\n"
        
        # Observation Space
        if 'observation_space_detail' in env_info:
            obs_detail = env_info['observation_space_detail']
            env_description += f"OBSERVATION SPACE: {obs_detail.get('type', 'Unknown')}\n"
            env_description += "=" * 90 + "\n"
            env_description += f"{'Num':<5} {'Observation':<45} {'Name':<15} {'Type':<25}\n"
            env_description += "-" * 90 + "\n"
            for obs in obs_detail.get('observations', []):
                env_description += f"{obs.get('num', 0):<5} {obs.get('observation', ''):<45} {obs.get('name', ''):<15} {obs.get('unit', ''):<25}\n"
            env_description += "=" * 90 + "\n\n"
        else:
            env_description += f"- Observation Space: {env_info.get('obs_type', 'Box')} ({env_info.get('obs_dims', 10)} dimensions)\n\n"
        
        # Add environment objective
        env_name = env_info.get('name', 'Unknown')
        if hasattr(config, 'get_environment_objective'):
            objective = config.get_environment_objective(env_name)
            env_description += f"TASK OBJECTIVE:\n{objective}\n\n"
        
        # Add reward structure (CRITICAL for LLM to understand the goal!)
        if 'reward_function' in env_info:
            reward_info = env_info['reward_function']
            env_description += "REWARD STRUCTURE:\n"
            env_description += "=" * 70 + "\n"
            
            # Goal - most important for LLM to understand
            if 'goal' in reward_info:
                env_description += f"Goal: {reward_info['goal']}\n\n"
            
            # Formula
            if 'formula' in reward_info:
                env_description += f"Formula: {reward_info['formula']}\n\n"
            
            # Detailed components
            for key, value in reward_info.items():
                if key not in ['goal', 'formula']:
                    env_description += f"  {key}: {value}\n"
            
            env_description += "=" * 70 + "\n\n"
        
        return env_description
    
    def _get_template_examples(self) -> str:
        """Return few-shot template examples."""
        return """
CRITICAL: Your code MUST follow this EXACT template structure.

TEMPLATE EXAMPLE - Simple PD Controller:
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
        action = self.kp * error - self.kd * velocity
        
        # Clip to valid range
        action = np.clip(action, -1.0, 1.0)
        
        # Return as array with correct dimensions
        return np.full(self.action_dims, action)
```

MANDATORY REQUIREMENTS:
1. Class MUST be named 'Policy' (exactly)
2. __init__ MUST have signature: def __init__(self, state_dims, action_dims)
3. MUST have method: def __call__(self, state)
4. DO NOT use other method names like compute_action, forward, etc.
5. Return numpy array with shape (action_dims,)
"""
    
    def _clean_code(self, code: str) -> str:
        """
        Remove markdown and clean code with robust validation.
        
        Returns:
            Cleaned code string, or original if cleaning fails
        """
        if not code or not code.strip():
            print("[OllamaLLM] WARNING: Received empty response from Ollama")
            return ""
        
        original_code = code
        
        # Step 1: Remove thinking tags
        code = re.sub(r'<think>.*?</think>', '', code, flags=re.DOTALL)
        code = re.sub(r'Thinking\.\.\..*?\.\.\.done thinking\.', '', code, flags=re.DOTALL)
        
        # Step 2: Try to extract from markdown blocks
        if "```python" in code:
            # Extract from ```python ... ```
            try:
                code = code.split("```python")[1].split("```")[0]
            except (IndexError, AttributeError):
                print("[OllamaLLM] WARNING: Failed to extract from ```python``` block")
        elif "```" in code:
            # Extract from generic ``` ... ```
            try:
                parts = code.split("```")
                if len(parts) >= 3:  # At least opening and closing
                    code = parts[1]
            except (IndexError, AttributeError):
                print("[OllamaLLM] WARNING: Failed to extract from ``` block")
        
        # Step 3: Clean whitespace
        code = code.strip()
        
        # Step 4: Validate result
        if not code:
            print("[OllamaLLM] WARNING: Code became empty after cleaning")
            print(f"[OllamaLLM] Original response (first 500 chars): {original_code[:500]}")
            
            # Try to find Python code in original by looking for class/def keywords
            import_match = re.search(r'(import .*?\n.*?class Policy.*?)(?:```|$)', original_code, re.DOTALL)
            if import_match:
                code = import_match.group(1).strip()
                print(f"[OllamaLLM] Recovered code from pattern matching: {len(code)} chars")
            else:
                print("[OllamaLLM] ERROR: Could not recover any code from response")
                return ""
        
        # Step 5: Minimal sanity check
        if "class Policy" not in code and "def " not in code:
            print("[OllamaLLM] WARNING: Cleaned code doesn't contain 'class Policy' or 'def'")
            print(f"[OllamaLLM] Cleaned result: {code[:200]}")
        
        return code
    
    def _validate_template(self, code: str) -> tuple:
        """
        Validate if code follows mandatory template.
        
        Returns:
            (is_valid, error_message)
        """
        errors = []
        
        # Check for PyTorch/Deep Learning (forbidden)
        if "nn.Module" in code or "torch.nn" in code:
            errors.append("CRITICAL: Do NOT use PyTorch nn.Module - this is a SIMPLE controller, not deep learning")
        
        if "super(Policy, self).__init__()" in code or "super().__init__()" in code:
            errors.append("CRITICAL: Do NOT use super().__init__() - class Policy should NOT inherit from anything")
        
        # Check class Policy()
        if "class Policy" not in code:
            errors.append("Missing 'class Policy' - class name MUST be 'Policy' (not Controller, Agent, etc.)")
        elif "class Policy(" in code and "class Policy():" not in code and "class Policy:" not in code:
            errors.append("CRITICAL: Use 'class Policy():' NOT 'class Policy(nn.Module)' or any other inheritance")
        
        # Check __init__ with correct parameters (PLURAL: state_dims, action_dims)
        if "def __init__(self, state_dims, action_dims)" not in code:
            if "def __init__(self, state_dim, action_dim)" in code:
                errors.append("WRONG PARAMETER NAMES: Use 'state_dims' and 'action_dims' (PLURAL) not 'state_dim, action_dim'")
            else:
                errors.append("Missing 'def __init__(self, state_dims, action_dims)' - this EXACT signature is MANDATORY")
        
        # Check __call__
        if "def __call__(self, state)" not in code:
            errors.append("Missing 'def __call__(self, state)' - this method is MANDATORY")
        
        # Detect wrong method names
        wrong_methods = []
        if "def compute_action" in code:
            wrong_methods.append("compute_action")
        if "def forward" in code:
            wrong_methods.append("forward")
        if "def get_action" in code:
            wrong_methods.append("get_action")
        
        if wrong_methods:
            errors.append(f"Found FORBIDDEN method names: {', '.join(wrong_methods)} - you MUST use 'def __call__(self, state)' ONLY")
        
        # Check for training code (forbidden)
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
        Generate code with validation and retry.
        
        Args:
            prompt: Initial prompt
            gen_num: Generation number (for logging)
            pop_num: Population number (for logging)
            max_attempts: Maximum attempts (default: 3)
            
        Returns:
            Valid code or raises exception
        """
        # Add few-shot examples to initial prompt
        full_prompt = prompt + "\n" + self._get_template_examples()
        
        for attempt in range(1, max_attempts + 1):
            print(f"[OllamaLLM] Code generation attempt {attempt}/{max_attempts} (Gen {gen_num}, Pop {pop_num})")
            
            # Generate code
            code = self._call_ollama(full_prompt)
            code = self._clean_code(code)
            
            # CRITICAL DEBUG: Check if code is empty after cleaning
            if not code or not code.strip():
                print(f"[OllamaLLM] ERROR: Code is empty after cleaning on attempt {attempt}")
                print(f"[OllamaLLM] This should not happen - check _call_ollama and _clean_code logs above")
                continue
            
            # Validate template
            is_valid, error_message = self._validate_template(code)
            
            if is_valid:
                print(f"[OllamaLLM] Template validation PASSED on attempt {attempt}")
                return code
            
            # Template invalid - give feedback to LLM
            print(f"[OllamaLLM] Template validation FAILED on attempt {attempt}")
            print(f"[OllamaLLM] Errors:{error_message}")
            
            if attempt < max_attempts:
                # Add specific feedback to prompt
                feedback_intensity = "CRITICAL" if attempt == 2 else "IMPORTANT"
                full_prompt += f"""

{feedback_intensity}: TEMPLATE VALIDATION ERROR (Attempt {attempt}/{max_attempts})

TEMPLATE VALIDATION FAILED:{error_message}

Your previous code did NOT follow the required template structure.
You MUST regenerate the code following the EXACT template requirements shown above.

Remember:
1. Class name MUST be 'Policy' (NOT Controller, Agent, etc.)
2. __init__ MUST have: def __init__(self, state_dims, action_dims)
3. MUST have method: def __call__(self, state)
4. DO NOT use other method names like compute_action, forward, etc.

Please regenerate the COMPLETE code following the template correctly.
"""
        
        # If we got here, all attempts failed
        error_msg = f"Failed to generate valid code after {max_attempts} attempts. Last errors:{error_message}"
        print(f"[OllamaLLM] ERROR: {error_msg}")
        print(f"[OllamaLLM] Returning EMPTY string - this will cause ImportError downstream")
        raise RuntimeError(error_msg)
    
    def _save_prompt_and_response(
        self,
        prompt: str,
        response: str,
        prompt_type: str,
        gen_num: int,
        pop_num: int,
        iteration: Optional[int] = None
    ):
        """Save prompt and response for debugging."""
        if not getattr(config, 'SAVE_PROMPTS_AND_FEEDBACK', True):
            return
        
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if iteration is None:
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_{prompt_type}"
        else:
            base_name = f"{timestamp}_gen{gen_num}_pop{pop_num}_iter{iteration}_{prompt_type}"
        
        # Save prompt
        prompt_file = os.path.join(self.prompts_dir, f"{base_name}_prompt.txt")
        with open(prompt_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"PROMPT TYPE: {prompt_type}\n")
            f.write(f"MODEL: {self.model} (Ollama)\n")
            f.write(f"GENERATION: {gen_num}\n")
            f.write(f"POPULATION: {pop_num}\n")
            if iteration is not None:
                f.write(f"ITERATION: {iteration}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(prompt)
        
        # Save response
        response_file = os.path.join(self.prompts_dir, f"{base_name}_response.txt")
        with open(response_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"RESPONSE FROM: {self.model}\n")
            f.write(f"TIMESTAMP: {timestamp}\n")
            f.write("=" * 80 + "\n\n")
            f.write(response)

    # ==========================================
    # Main interface methods (same as LocalLLMWrapper)
    # ==========================================
    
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
        Analyze video and return textual feedback.
        
        Args:
            video_path: Path to video
            env_info: Environment information dict
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            is_reference: If True, this is a demonstration video
            
        Returns:
            Textual analysis of the video
        """
        print(f"[OllamaLLM] Analyzing video: {video_path}")
        
        num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 10)
        frames = self._extract_frames_as_base64(video_path, num_frames)
        
        if not frames:
            return "Could not extract frames from video."
        
        print(f"[OllamaLLM] Extracted {len(frames)} frames")
        
        env_name = env_info.get('name', 'Unknown')
        
        # Always include environment objective in video analysis
        env_objective = ""
        if hasattr(config, 'get_environment_objective'):
            objective = config.get_environment_objective(env_name)
            env_objective = f"\n\nTASK OBJECTIVE:\n{objective}\n"
        
        if is_reference:
            prompt = f"""Analyze this REFERENCE/DEMONSTRATION video of a well-trained agent in {env_name}.
This shows the IDEAL behavior that we want to replicate.
{env_objective}
Describe:
1. What successful movements/strategies does the agent use?
2. How does it achieve the goal efficiently?
3. Key characteristics of good performance.

Be specific about the behaviors that lead to success."""
        else:
            prompt = f"""Analyze this video of a robot/agent attempting the task in {env_name}.
{env_objective}
Describe:
1. What is the agent doing?
2. Is it making progress toward the goal?
3. What problems or inefficiencies do you observe?
4. What specific improvements would help?

Be specific and actionable in your feedback."""
        
        analysis = self._call_ollama(prompt, images=frames)
        analysis = self._clean_code(analysis)  # Remove thinking tags
        
        self._save_prompt_and_response(
            prompt=prompt,
            response=analysis,
            prompt_type="analyze_video",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=iteration
        )
        
        return analysis
    
    def generate_initial_policy(
        self,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0
    ) -> str:
        """
        Generate initial policy code WITH DISCRETE/CONTINUOUS DETECTION.
        
        Args:
            env_info: Environment information dict
            gen_num: Generation number
            pop_num: Population number
            
        Returns:
            Python code string
        """
        print(f"[OllamaLLM] Generating initial policy (Gen {gen_num}, Pop {pop_num})")
        
        # STEP 1: Detect if discrete or continuous
        is_discrete = env_info.get('action_type', '').lower() == 'discrete'
        action_range = env_info.get('action_dims', 4) - 1 if env_info.get('action_dims', 4) > 0 else 0
        
        print(f"[OllamaLLM] Action type: {'DISCRETE' if is_discrete else 'CONTINUOUS'}")
        print(f"[OllamaLLM] Action range: 0 to {action_range}" if is_discrete else f"[OllamaLLM] Action dims: {env_info.get('action_dims', 'unknown')}")
        
        # STEP 2: Build environment description
        env_description = self._build_env_description(env_info)
        
        # STEP 3: Create SPECIFIC template based on action type
        if is_discrete:
            # EXPLICIT TEMPLATE FOR DISCRETE ACTIONS
            template_section = f"""
CRITICAL ACTION REQUIREMENTS FOR THIS ENVIRONMENT:
================================================================================
THIS ENVIRONMENT USES **DISCRETE ACTIONS**

You MUST return a SINGLE INTEGER from 0 to {action_range}.

CORRECT EXAMPLES:
  return 0          # Action 0
  return 1          # Action 1  
  return 2          # Action 2
  return int(action_choice)  # Convert to int if needed

WRONG EXAMPLES (WILL CAUSE ERRORS):
  return np.array([0.5, 0.3])      # [X] NO ARRAYS!
  return [main_thrust, side_thrust] # [X] NO LISTS!
  return np.array([action])         # [X] NO ARRAYS!
  return action                     # [X] Must be int, not float!

TEMPLATE FOR DISCRETE ACTIONS:
================================================================================
import numpy as np
# Add other imports if needed

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        # Add any initialization needed (thresholds, gains, etc.)
    
    def __call__(self, state):
        # Extract state components
        # For {env_info.get('name', 'this environment')}, state has {env_info.get('obs_dims', 'N')} values
        
        # YOUR CONTROLLER LOGIC HERE
        # Use state information to choose ONE action
        
        # Example with simple rules:
        # if state[0] > 0:
        #     action = 1
        # else:
        #     action = 2
        
        # CRITICAL: Return MUST be a single integer (0 to {action_range})
        action = 0  # Replace with your logic
        return int(action)
================================================================================
"""
        else:
            # EXPLICIT TEMPLATE FOR CONTINUOUS ACTIONS
            action_dims = env_info.get('action_dims', 2)
            template_section = f"""
CRITICAL ACTION REQUIREMENTS FOR THIS ENVIRONMENT:
================================================================================
THIS ENVIRONMENT USES **CONTINUOUS ACTIONS**

You MUST return a NumPy array with {action_dims} values.

CORRECT EXAMPLES:
  return np.array([force1, force2])        # For 2D action space
  return np.array([thrust])                # For 1D action space
  return np.clip(action, -1.0, 1.0)       # Clipped array

WRONG EXAMPLES (WILL CAUSE ERRORS):
  return 0                # [X] NO INTEGERS!
  return int(action)      # [X] NO INTEGERS!
  return [force1, force2] # [X] Must be numpy array!

TEMPLATE FOR CONTINUOUS ACTIONS:
================================================================================
import numpy as np
# Add other imports if needed

class Policy():
    def __init__(self, state_dims, action_dims):
        self.state_dims = state_dims
        self.action_dims = action_dims
        # Add any initialization needed (PID gains, thresholds, etc.)
    
    def __call__(self, state):
        # Extract state components
        # For {env_info.get('name', 'this environment')}, state has {env_info.get('obs_dims', 'N')} values
        
        # YOUR CONTROLLER LOGIC HERE
        # Calculate action values based on state
        
        # Example with PID control:
        # error = target - state[0]
        # action1 = kp * error
        # action2 = kd * state[1]
        
        # CRITICAL: Return MUST be numpy array with {action_dims} values
        action = np.zeros({action_dims})  # Replace with your logic
        return action
================================================================================
"""
        
        # STEP 4: Build prompt that INCLUDES the template
        prompt = (
            "Design a controller for this dynamic system.\n\n"
            "You can use any control approach:\n"
            "- PID control\n"
            "- State machines\n"
            "- Heuristic rules\n"
            "- Neural networks (with fixed weights)\n"
            "- Mathematical models\n"
            "- Any other control method\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            "\n"
            f"{template_section}"
            "\n"
            "TASK:\n"
            "Create a Python class that:\n"
            "1. Follows the EXACT template structure shown above\n"
            "2. Takes state as input and returns action within valid range\n"
            "3. Uses intelligent control logic appropriate for the task\n"
            "4. Is well-structured and efficient\n\n"
            "CRITICAL: Return ONLY the complete Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Use retry with validation
        code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        self._save_prompt_and_response(
            prompt=prompt,
            response=code,
            prompt_type="initial_policy",
            gen_num=gen_num,
            pop_num=pop_num
        )
        
        return code
    
    def generate_variation(
        self,
        base_code: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0,
        parent_reward: Optional[float] = None
    ) -> str:
        """
        Generate variation of base policy.
        
        Args:
            base_code: Base code to vary
            env_info: Environment information dict
            gen_num: Generation number
            pop_num: Population number
            parent_reward: Best reward of parent policy (optional)
            
        Returns:
            Python code string
        """
        print(f"[OllamaLLM] Generating variation (Gen {gen_num}, Pop {pop_num})")
        
        env_description = self._build_env_description(env_info)
        
        # Build parent reward info if available
        parent_info = ""
        if parent_reward is not None:
            parent_info = f"Parent reward to improve upon: {parent_reward:.2f}\n\n"
        
        prompt = (
            "Create a VARIATION of this controller.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}"
            f"{parent_info}"
            "BASE CONTROLLER:\n"
            f"{base_code}\n\n"
            "TASK:\n"
            "Create a moderate variation that:\n"
            "1. Keeps the EXACT template structure (class Policy, __init__, __call__)\n"
            "2. Adjusts parameters, thresholds, or control gains\n"
            "3. Maintains code structure and interface\n"
            "4. Explores improvements incrementally\n\n"
            "CRITICAL: Return ONLY the complete Python code for the variation.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Use retry with validation
        code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        self._save_prompt_and_response(
            prompt=prompt + "\n" + self._get_template_examples(),
            response=code,
            prompt_type="variation",
            gen_num=gen_num,
            pop_num=pop_num
        )
        
        return code
    
    def generate_aggressive_variation(
        self,
        base_code: str,
        env_info: Dict,
        gen_num: int = 0,
        pop_num: int = 0
    ) -> str:
        """
        Generate aggressive/bold variation.
        
        Args:
            base_code: Base code to vary
            env_info: Environment information dict
            gen_num: Generation number
            pop_num: Population number
            
        Returns:
            Python code string
        """
        print(f"[OllamaLLM] Generating aggressive variation (Gen {gen_num}, Pop {pop_num})")
        
        env_description = self._build_env_description(env_info)
        
        prompt = (
            "Create a BOLD, EXPERIMENTAL variation of this controller.\n\n"
            "IMPORTANT: Make SIGNIFICANT changes to explore new approaches:\n"
            "- Try completely different control strategies\n"
            "- Experiment with alternative algorithms\n"
            "- Add complex behaviors or state machines\n"
            "- Test unconventional ideas\n"
            "- Don't be afraid to restructure significantly\n\n"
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
            "EXAMPLES OF BOLD CHANGES:\n"
            "- Switch from PID to state machine\n"
            "- Add predictive models\n"
            "- Implement adaptive control\n"
            "- Use completely different thresholds\n\n"
            "CRITICAL: Return ONLY the complete Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )
        
        # Use retry with validation
        code = self._generate_code_with_retry(
            prompt=prompt,
            gen_num=gen_num,
            pop_num=pop_num,
            max_attempts=3
        )
        
        self._save_prompt_and_response(
            prompt=prompt + "\n" + self._get_template_examples(),
            response=code,
            prompt_type="aggressive_variation",
            gen_num=gen_num,
            pop_num=pop_num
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
        Improve existing policy based on feedback.
        
        Args:
            current_code: Current code
            feedback: Dictionary with feedback (rewards, metrics, etc.)
            env_info: Environment information dict
            video_path: Path to video (optional)
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            
        Returns:
            Improved Python code string
        """
        print(f"[OllamaLLM] Improving policy (Gen {gen_num}, Pop {pop_num}, Iter {iteration})")
        
        env_description = self._build_env_description(env_info)
        
        # Build feedback text
        feedback_text = "PERFORMANCE FEEDBACK:\n"
        
        # Get reward info directly from feedback (not nested in 'results')
        avg_reward = feedback.get('avg', 0)
        best_reward = feedback.get('best', 0)
        best_historical = feedback.get('best_historical', None)
        best_reward_ever = feedback.get('best_reward_ever', None)
        episode_rewards = feedback.get('episode_rewards', [])
        
        feedback_text += f"- Average Reward: {avg_reward:.2f}\n"
        feedback_text += f"- Best Reward (this execution): {best_reward:.2f}\n"
        
        # Add best historical reward if available (critical for tracking progress!)
        if best_historical is not None and best_historical > -float('inf'):
            feedback_text += f"- Best Reward (this population, all iterations): {best_historical:.2f}\n"
        
        # Add GLOBAL best reward (most important for context!)
        if best_reward_ever is not None and best_reward_ever > -float('inf'):
            feedback_text += f"- BEST REWARD EVER (global, all populations): {best_reward_ever:.2f}\n"
        
        if episode_rewards:
            feedback_text += f"- Episode Rewards: {episode_rewards}\n"
        
        # Add metrics if available
        metrics = feedback.get('metrics', None)
        if metrics and config.SHOW_DETAILED_METRICS:
            feedback_text += "\nDETAILED METRICS:\n"
            for key, value in metrics.items():
                if isinstance(value, float):
                    feedback_text += f"  {key}: {value:.4f}\n"
                elif isinstance(value, dict):
                    feedback_text += f"  {key}:\n"
                    for k, v in value.items():
                        feedback_text += f"    {k}: {v}\n"
                else:
                    feedback_text += f"  {key}: {value}\n"
        
        # Add visual feedback if available
        visual_feedback = feedback.get('visual_feedback', '')
        if visual_feedback:
            feedback_text += f"\nVISUAL ANALYSIS:\n{visual_feedback}\n"
        
        # Add reference demo analysis if available
        reference_demo = feedback.get('reference_demo_analysis', '')
        if reference_demo:
            feedback_text += f"\nREFERENCE BEHAVIOR:\n{reference_demo}\n"
        
        # Handle video: either description OR frames, based on flag
        video_content = None
        if video_path:
            if getattr(config, 'SEND_VIDEO_DESCRIPTION', True):
                # Send textual description only
                video_analysis = self.analyze_video(
                    video_path=video_path,
                    env_info=env_info,
                    gen_num=gen_num,
                    pop_num=pop_num,
                    iteration=iteration
                )
                feedback_text += f"\nVIDEO ANALYSIS:\n{video_analysis}\n"
            else:
                # Send frames directly (no description)
                num_frames = getattr(config, 'NUM_FRAMES_PER_VIDEO', 10)
                video_content = self._extract_frames_as_base64(video_path, num_frames)
                if video_content:
                    feedback_text += f"\n[Video frames attached: {len(video_content)} frames]\n"
        
        # Build analysis instructions based on available feedback
        analysis_instructions = ""
        if reference_demo:
            # Dual-video mode: reference + current
            analysis_instructions = """
YOUR GOAL:
Make your controller replicate the REFERENCE behavior shown above.
Compare your current behavior with the reference and identify what needs to change.

ANALYSIS STEPS:
1. Study the REFERENCE behavior:
   - What movement patterns does it use?
   - How does it coordinate its actions?
   - What timing and rhythm does it follow?

2. Compare with YOUR CURRENT behavior:
   - What is different from the reference?
   - What mistakes is your controller making?
   - What behaviors should change?

3. Identify SPECIFIC CHANGES needed:
   - Which parameters need adjustment?
   - Which control strategies should be modified?
   - How can you make it more like the reference?

Priority order:
1. MATCH the reference's movement patterns (highest priority)
2. REPLICATE the reference's coordination and timing
3. ADOPT the reference's control strategy
4. Maintain or improve stability

"""
        else:
            # Single evaluation mode
            analysis_instructions = """
ANALYSIS STEPS:
1. What behaviors need to change based on the performance feedback?
2. How can the control logic be improved?
3. Are there edge cases not being handled?

"""
        
        prompt = (
            "You are improving a controller for a dynamic system based on performance feedback.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}\n"
            f"{feedback_text}\n"
            f"{analysis_instructions}"
            "CURRENT CONTROLLER:\n"
            f"{current_code}\n\n"
            "TASK:\n"
            "Analyze the feedback and improve the controller.\n\n"
            "CRITICAL: Return ONLY the complete improved Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )

        # Call with or without frames
        code = self._call_ollama(prompt, images=video_content)
        code = self._clean_code(code)
        
        self._save_prompt_and_response(
            prompt=prompt,
            response=code,
            prompt_type="improve_policy",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=iteration
        )
        
        return code
    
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
        Fix errors in code.
        
        Args:
            broken_code: Code with errors
            error_message: Error message
            env_info: Environment information dict
            gen_num: Generation number
            pop_num: Population number
            iteration: Iteration number
            
        Returns:
            Fixed Python code string
        """
        print(f"[OllamaLLM] Fixing code errors (Gen {gen_num}, Pop {pop_num})")
        
        env_description = self._build_env_description(env_info)
        template_examples = self._get_template_examples()
        
        prompt = (
            "Fix the errors in this controller code.\n\n"
            "CRITICAL: Return ONLY valid Python code. No explanations, no markdown.\n\n"
            f"{env_description}\n"
            f"ERROR MESSAGE:\n{error_message}\n\n"
            "BROKEN CODE:\n"
            f"{broken_code}\n\n"
            f"{template_examples}\n\n"
            "TASK:\n"
            "Fix the code to eliminate all errors.\n"
            "Maintain the same general logic but ensure it runs correctly.\n"
            "Make sure to follow the template structure exactly.\n\n"
            "CRITICAL: Return ONLY the complete fixed Python code.\n"
            "No explanations, no markdown (no ```python), just pure Python code.\n"
        )

        code = self._call_ollama(prompt)
        code = self._clean_code(code)
        
        self._save_prompt_and_response(
            prompt=prompt,
            response=code,
            prompt_type="fix_errors",
            gen_num=gen_num,
            pop_num=pop_num,
            iteration=iteration
        )
        
        return code
    
    def generate(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Generic generation method for compatibility with LLMManager interface.
        
        Args:
            prompt: Text prompt
            image_paths: Optional list of image paths
            **kwargs: Additional arguments (ignored for compatibility)
            
        Returns:
            Generated text response
        """
        images_base64 = None
        if image_paths:
            images_base64 = []
            for img_path in image_paths:
                try:
                    with open(img_path, 'rb') as f:
                        img_base64 = base64.b64encode(f.read()).decode('utf-8')
                        images_base64.append(img_base64)
                except Exception as e:
                    print(f"[OllamaLLM] Warning: Could not load image {img_path}: {e}")
        
        response = self._call_ollama(prompt, images=images_base64)
        return self._clean_code(response)
    
    def _supports_video(self) -> bool:
        """Indicates if video analysis is supported."""
        return True


# Convenience function
def create_ollama_llm(
    model: str = None,
    host: str = None,
    prompts_dir: str = "outputs/prompts"
) -> OllamaLLMWrapper:
    """Create an Ollama LLM wrapper with default settings."""
    return OllamaLLMWrapper(
        model=model or getattr(config, 'OLLAMA_MODEL_32B', 'qwen3-vl:32b'),
        host=host or getattr(config, 'OLLAMA_HOST', 'http://localhost:11434'),
        prompts_dir=prompts_dir
    )


if __name__ == "__main__":
    print("Testing OllamaLLMWrapper...")
    
    try:
        llm = OllamaLLMWrapper()
        
        # Test with mock env_info
        env_info = {
            'name': 'Reacher-v5',
            'action_dims': 2,
            'obs_dims': 10,
            'action_type': 'Box',
            'obs_type': 'Box',
            'description': 'Reach target with robotic arm',
            'category': 'Manipulation',
            'difficulty': 'Easy'
        }
        
        print("\nGenerating initial policy...")
        code = llm.generate_initial_policy(env_info)
        print(f"Generated code (first 500 chars):\n{code[:500]}...")
        
        print("\n[OK] Test passed!")
        
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
